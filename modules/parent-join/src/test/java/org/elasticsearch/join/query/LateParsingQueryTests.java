/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.join.query;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field.Store;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.document.SortedDocValuesField;
import org.apache.lucene.document.StringField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.MultiReader;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.index.OrdinalMap;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.join.ScoreMode;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.Directory;
import org.apache.lucene.tests.util.RamUsageTester;
import org.apache.lucene.util.BytesRef;
import org.elasticsearch.common.breaker.CircuitBreakingException;
import org.elasticsearch.common.breaker.NoopCircuitBreaker;
import org.elasticsearch.common.lucene.search.Queries;
import org.elasticsearch.core.IOUtils;
import org.elasticsearch.index.fielddata.IndexFieldDataCache;
import org.elasticsearch.index.fielddata.plain.SortedSetOrdinalsIndexFieldData;
import org.elasticsearch.indices.breaker.NoneCircuitBreakerService;
import org.elasticsearch.join.query.HasChildQueryBuilder.LateParsingQuery;
import org.elasticsearch.search.aggregations.support.CoreValuesSourceType;
import org.elasticsearch.search.internal.ContextIndexSearcher;
import org.elasticsearch.test.ESTestCase;
import org.junit.After;
import org.junit.Before;

import java.io.IOException;
import java.lang.reflect.Field;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicLong;

import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.hamcrest.Matchers.hasItem;
import static org.hamcrest.Matchers.instanceOf;
import static org.hamcrest.Matchers.lessThanOrEqualTo;
import static org.hamcrest.Matchers.not;

/**
 * Tests that {@link LateParsingQuery#rewrite} reserves what the join keeps on the request circuit breaker until the searcher closes, and
 * runs the child query on a searcher that charges its execution memory.
 */
public class LateParsingQueryTests extends ESTestCase {

    private static final String JOIN_FIELD = "join#parent";
    private static final String TYPE_FIELD = "type";
    private static final String CHILD_VALUE_FIELD = "n";
    private static final int PARENTS = 5000;
    private static final String LABEL = HasChildQueryBuilder.NAME;
    /** The join query's own fields and strings, which the reservation leaves out. */
    private static final long JOIN_QUERY_OVERHEAD = 512;

    private Directory directory;
    private DirectoryReader reader;
    private SortedSetOrdinalsIndexFieldData fieldData;

    /** {@link #PARENTS} parents, each followed by its one child, in one segment or spread over a few. */
    @Before
    public void indexParentsAndChildren() throws IOException {
        directory = newDirectory();
        int segments = randomIntBetween(1, 3);
        try (IndexWriter writer = new IndexWriter(directory, new IndexWriterConfig(null).setMergePolicy(NoMergePolicy.INSTANCE))) {
            for (int parent = 0; parent < PARENTS; parent++) {
                BytesRef id = new BytesRef("p" + parent);
                Document parentDoc = new Document();
                parentDoc.add(new StringField(TYPE_FIELD, "parent", Store.NO));
                parentDoc.add(new SortedDocValuesField(JOIN_FIELD, id));
                writer.addDocument(parentDoc);
                Document childDoc = new Document();
                childDoc.add(new StringField(TYPE_FIELD, "child", Store.NO));
                childDoc.add(new SortedDocValuesField(JOIN_FIELD, id));
                childDoc.add(new LongPoint(CHILD_VALUE_FIELD, parent));
                writer.addDocument(childDoc);
                if ((parent + 1) % (PARENTS / segments) == 0) {
                    writer.commit();
                }
            }
        }
        reader = DirectoryReader.open(directory);
        fieldData = new SortedSetOrdinalsIndexFieldData(
            new IndexFieldDataCache.None(),
            JOIN_FIELD,
            CoreValuesSourceType.KEYWORD,
            new NoneCircuitBreakerService(),
            (values, name) -> {
                throw new UnsupportedOperationException("scripts are not used");
            }
        );
    }

    @After
    public void closeReader() throws IOException {
        IOUtils.close(reader, directory);
    }

    public void testJoinValueCountMatchesTheParents() throws IOException {
        OrdinalMap ordinalMap = fieldData.loadGlobal(reader).getOrdinalMap();
        assertThat(LateParsingQuery.joinValueCount(reader, JOIN_FIELD, ordinalMap), equalTo((long) PARENTS));
        assertThat(LateParsingQuery.joinValueCount(new MultiReader(), JOIN_FIELD, null), equalTo(0L));
    }

    public void testWithoutScoresChargesTheBitSetUntilClose() throws IOException {
        assertChargesWhatTheJoinKeeps(ScoreMode.None, HasChildQueryBuilder.DEFAULT_MIN_CHILDREN);
    }

    public void testWithScoresChargesEveryBlockUntilClose() throws IOException {
        assertChargesWhatTheJoinKeeps(randomFrom(ScoreMode.Max, ScoreMode.Min, ScoreMode.Total), HasChildQueryBuilder.DEFAULT_MIN_CHILDREN);
    }

    public void testAvgChargesScoresAndOccurrencesUntilClose() throws IOException {
        assertChargesWhatTheJoinKeeps(ScoreMode.Avg, HasChildQueryBuilder.DEFAULT_MIN_CHILDREN);
    }

    public void testMinChildrenChargesOccurrencesUntilClose() throws IOException {
        assertChargesWhatTheJoinKeeps(randomFrom(ScoreMode.values()), 2);
    }

    public void testChildQueryIsChargedAndReleasedDuringRewrite() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newSearcher(breaker);
        long expected = LateParsingQuery.collectorBytes(PARENTS, ScoreMode.None, 1, Integer.MAX_VALUE);

        searcher.rewrite(joinQuery(ScoreMode.None, 1));

        assertThat("the child range is charged", breaker.labels, hasItem("pointrange-execution"));
        assertThat("and released before the rewrite returns", breaker.getUsed(), equalTo(expected));
        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testTripChargesNothing() throws IOException {
        long expected = LateParsingQuery.collectorBytes(PARENTS, ScoreMode.Avg, 1, Integer.MAX_VALUE);
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(expected - 1);
        ContextIndexSearcher searcher = newSearcher(breaker);

        CircuitBreakingException e = expectThrows(CircuitBreakingException.class, () -> searcher.rewrite(joinQuery(ScoreMode.Avg, 1)));

        assertThat(e.getMessage(), equalTo("tripped on [" + LABEL + "]"));
        assertThat(breaker.getUsed(), equalTo(0L));
        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testWithoutBreakerStillJoins() throws IOException {
        ContextIndexSearcher searcher = new ContextIndexSearcher(
            reader,
            new BM25Similarity(),
            null,
            IndexSearcher.getDefaultQueryCachingPolicy(),
            false
        );
        Query rewritten = searcher.rewrite(joinQuery(ScoreMode.None, 1));
        assertThat(rewritten, not(instanceOf(LateParsingQuery.class)));
        assertThat(searcher.count(rewritten), equalTo(PARENTS));
        searcher.close();

        Query onPlainSearcher = new IndexSearcher(reader).rewrite(joinQuery(ScoreMode.None, 1));
        assertThat(new IndexSearcher(reader).count(onPlainSearcher), equalTo(PARENTS));
    }

    public void testCollectorBytesForNoValues() {
        assertThat(LateParsingQuery.collectorBytes(0, randomFrom(ScoreMode.values()), 1, Integer.MAX_VALUE), equalTo(0L));
    }

    /**
     * The child query reaches every parent, so the join touches every score and occurrence block: what it keeps is then the worst case
     * that is reserved, give or take the join query's own fields.
     */
    private void assertChargesWhatTheJoinKeeps(ScoreMode scoreMode, int minChildren) throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newSearcher(breaker);

        Query rewritten = searcher.rewrite(joinQuery(scoreMode, minChildren));

        assertThat(rewritten, not(instanceOf(LateParsingQuery.class)));
        long charged = breaker.getUsed();
        long expected = LateParsingQuery.collectorBytes(PARENTS, scoreMode, minChildren, Integer.MAX_VALUE);
        assertThat(charged, equalTo(expected));
        assertThat(breaker.untilClose(), contains(expected));
        long kept = keptByJoin(rewritten);
        assertThat(charged, greaterThanOrEqualTo(kept - JOIN_QUERY_OVERHEAD));
        assertThat(charged, lessThanOrEqualTo(kept));
        // Every parent has one child, which min_children of 2 rejects.
        assertThat("the joined query still runs", searcher.count(rewritten), equalTo(minChildren <= 1 ? PARENTS : 0));

        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    private ContextIndexSearcher newSearcher(TrackingCircuitBreaker breaker) throws IOException {
        ContextIndexSearcher searcher = new ContextIndexSearcher(
            reader,
            new BM25Similarity(),
            null,
            IndexSearcher.getDefaultQueryCachingPolicy(),
            false
        );
        searcher.setCircuitBreaker(breaker);
        return searcher;
    }

    /** {@code has_child} with a child query reaching every child, and so every parent. */
    private LateParsingQuery joinQuery(ScoreMode scoreMode, int minChildren) {
        Query childQuery = Queries.filtered(
            LongPoint.newRangeQuery(CHILD_VALUE_FIELD, 0, Long.MAX_VALUE),
            new TermQuery(new Term(TYPE_FIELD, "child"))
        );
        return new LateParsingQuery(
            new TermQuery(new Term(TYPE_FIELD, "parent")),
            childQuery,
            minChildren,
            Integer.MAX_VALUE,
            JOIN_FIELD,
            scoreMode,
            fieldData,
            new BM25Similarity(),
            LABEL
        );
    }

    /** The heap the rewritten join query keeps, leaving out the queries, ordinal map and reader it only refers to. */
    private static long keptByJoin(Query rewritten) {
        return RamUsageTester.ramUsed(rewritten, new RamUsageTester.Accumulator() {
            @Override
            public long accumulateObject(Object o, long shallowSize, Map<Field, Object> fieldValues, Collection<Object> queue) {
                for (Object value : fieldValues.values()) {
                    if (value instanceof Query == false && value instanceof OrdinalMap == false && value instanceof Enum<?> == false) {
                        queue.add(value);
                    }
                }
                return shallowSize;
            }
        });
    }

    /** Request breaker recording what is in use and the labels it was charged under. A negative limit never trips. */
    private static final class TrackingCircuitBreaker extends NoopCircuitBreaker {
        private final long limit;
        private final AtomicLong used = new AtomicLong();
        private final List<String> labels = new CopyOnWriteArrayList<>();
        private final List<Long> untilClose = new CopyOnWriteArrayList<>();

        TrackingCircuitBreaker(long limit) {
            super("request");
            this.limit = limit;
        }

        @Override
        public void addEstimateBytesAndMaybeBreak(long bytes, String label) throws CircuitBreakingException {
            long current = used.addAndGet(bytes);
            if (limit >= 0 && current > limit) {
                used.addAndGet(-bytes);
                throw new CircuitBreakingException("tripped on [" + label + "]", bytes, limit, Durability.TRANSIENT);
            }
            labels.add(label);
            if (LABEL.equals(label)) {
                untilClose.add(bytes);
            }
        }

        @Override
        public void addWithoutBreaking(long bytes) {
            used.addAndGet(bytes);
        }

        @Override
        public long getUsed() {
            return used.get();
        }

        List<Long> untilClose() {
            return untilClose;
        }
    }
}
