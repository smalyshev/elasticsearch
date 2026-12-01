/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.search.internal;

import org.apache.lucene.document.Document;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.Scorable;
import org.apache.lucene.search.ScoreMode;
import org.apache.lucene.search.SimpleCollector;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.Directory;
import org.elasticsearch.common.breaker.CircuitBreakingException;
import org.elasticsearch.core.IOUtils;
import org.elasticsearch.core.SuppressForbidden;
import org.elasticsearch.search.internal.BreakerWeightTestUtils.TrackingCircuitBreaker;
import org.elasticsearch.test.ESTestCase;
import org.junit.After;
import org.junit.Before;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

import static org.elasticsearch.search.internal.BreakerWeightTestUtils.newContextIndexSearcher;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.everyItem;
import static org.hamcrest.Matchers.greaterThan;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.nullValue;
import static org.hamcrest.Matchers.sameInstance;

/**
 * Tests {@link ContextIndexSearcher#newAccountingSearcher}, the plain searcher for code that searches through
 * {@link IndexSearcher#search(Query, org.apache.lucene.search.Collector)}, and {@link ContextIndexSearcher#chargeUntilClose}.
 */
public class AccountingSearcherTests extends ESTestCase {

    private static final String FIELD = "f";
    private static final int SEGMENTS = 3;
    private static final int DOCS_PER_SEGMENT = 2000;

    private Directory directory;
    private DirectoryReader reader;

    @Before
    public void indexSegments() throws IOException {
        directory = newDirectory();
        try (IndexWriter writer = new IndexWriter(directory, new IndexWriterConfig(null).setMergePolicy(NoMergePolicy.INSTANCE))) {
            for (int segment = 0; segment < SEGMENTS; segment++) {
                for (int i = 0; i < DOCS_PER_SEGMENT; i++) {
                    Document doc = new Document();
                    doc.add(new LongPoint(FIELD, i));
                    writer.addDocument(doc);
                }
                writer.commit();
            }
        }
        reader = DirectoryReader.open(directory);
        assertThat(reader.leaves(), hasSize(SEGMENTS));
    }

    @After
    public void closeReader() throws IOException {
        IOUtils.close(reader, directory);
    }

    /** Matches three quarters of every segment, so each leaf builds a dense bit set that is charged. */
    private static Query denseRange() {
        return LongPoint.newRangeQuery(FIELD, 0, DOCS_PER_SEGMENT * 3 / 4);
    }

    public void testChargesEachLeafAndReleasesItBeforeTheNext() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(breaker);
        IndexSearcher accounting = searcher.newAccountingSearcher(new BM25Similarity());

        UsedAtLeafStart collector = new UsedAtLeafStart(breaker);
        search(accounting, denseRange(), collector);

        assertThat(collector.hits, equalTo(SEGMENTS * (DOCS_PER_SEGMENT * 3 / 4 + 1)));
        assertThat("every leaf is charged", breaker.charges(), hasSize(SEGMENTS));
        assertThat(breaker.charges(), everyItem(greaterThan(0L)));
        assertThat("each leaf starts with the previous one released", collector.usedAtLeafStart, everyItem(equalTo(0L)));
        assertThat("released as the search goes, not when the searcher closes", breaker.getUsed(), equalTo(0L));
        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testOuterSearchLeavesAreNotReleasedByTheInnerSearch() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(breaker);
        LeafReaderContext leaf = reader.leaves().get(0);
        searcher.chargeLeaf(leaf, 100, "outer");

        search(searcher.newAccountingSearcher(new BM25Similarity()), denseRange(), new UsedAtLeafStart(breaker));

        assertThat("the inner search released only its own charges", breaker.getUsed(), equalTo(100L));
        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testTripLeavesNothingCharged() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(16L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(breaker);

        expectThrows(
            CircuitBreakingException.class,
            () -> search(searcher.newAccountingSearcher(new BM25Similarity()), denseRange(), new UsedAtLeafStart(breaker))
        );

        assertThat(breaker.getUsed(), equalTo(0L));
        searcher.close();
    }

    public void testWithoutBreakerSearchesAsAPlainSearcher() throws IOException {
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        BM25Similarity similarity = new BM25Similarity();
        IndexSearcher accounting = searcher.newAccountingSearcher(similarity);

        assertThat(accounting.getQueryCache(), nullValue());
        assertThat(accounting.getSimilarity(), sameInstance(similarity));
        assertThat(accounting.getIndexReader(), sameInstance(searcher.getIndexReader()));
        UsedAtLeafStart collector = new UsedAtLeafStart(null);
        search(accounting, denseRange(), collector);
        assertThat(collector.hits, equalTo(new IndexSearcher(reader).count(denseRange())));
        assertThat(searcher.hasLeafExecutionAccounting(), equalTo(false));
        searcher.close();
    }

    /** Queries that capture the breaker or charge themselves in {@code createWeight} get the owner's from the accounting searcher. */
    public void testResolvesToTheOwnersBreakerAndCharger() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        IndexSearcher accounting = searcher.newAccountingSearcher(new BM25Similarity());
        assertThat(ContextIndexSearcher.circuitBreakerOrNull(accounting), nullValue());
        assertThat(ContextIndexSearcher.getLeafCharger(accounting), sameInstance(ContextIndexSearcher.LeafCharger.NONE));

        searcher.setCircuitBreaker(breaker);
        assertThat(ContextIndexSearcher.circuitBreakerOrNull(accounting), sameInstance(breaker));
        ContextIndexSearcher.getLeafCharger(accounting).charge(reader.leaves().get(0), 100, "self-charging");
        assertThat(breaker.getUsed(), equalTo(100L));

        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testChargeUntilCloseIsHeldUntilTheSearcherCloses() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(breaker);
        ContextIndexSearcher derived = searcher.withQueryCache(null);

        searcher.chargeUntilClose(100, "until-close");
        derived.chargeUntilClose(50, "until-close");
        search(searcher.newAccountingSearcher(new BM25Similarity()), denseRange(), new UsedAtLeafStart(breaker));
        assertThat("held through a search", breaker.getUsed(), equalTo(150L));

        derived.close();
        assertThat("a derived searcher does not release the shared ledger", breaker.getUsed(), equalTo(150L));
        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testChargeUntilCloseTripRecordsNothing() throws IOException {
        TrackingCircuitBreaker breaker = new TrackingCircuitBreaker(50L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(breaker);

        expectThrows(CircuitBreakingException.class, () -> searcher.chargeUntilClose(100, "until-close"));
        assertThat(breaker.getUsed(), equalTo(0L));
        searcher.chargeUntilClose(40, "until-close");
        assertThat(breaker.getUsed(), equalTo(40L));

        searcher.close();
        assertThat(breaker.getUsed(), equalTo(0L));
    }

    public void testChargeUntilCloseWithoutBreakerIsANoop() throws IOException {
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.chargeUntilClose(100, "until-close");
        searcher.close();
    }

    public void testChargeUntilCloseIsReleasedWhenTheBreakerIsReplaced() throws IOException {
        TrackingCircuitBreaker first = new TrackingCircuitBreaker(-1L);
        TrackingCircuitBreaker second = new TrackingCircuitBreaker(-1L);
        ContextIndexSearcher searcher = newContextIndexSearcher(reader);
        searcher.setCircuitBreaker(first);
        searcher.chargeUntilClose(100, "until-close");

        searcher.setCircuitBreaker(second);

        assertThat(first.getUsed(), equalTo(0L));
        assertThat(second.charges(), empty());
        searcher.close();
        assertThat(second.getUsed(), equalTo(0L));
    }

    @SuppressForbidden(reason = "searches the way JoinUtil does, which is what the accounting searcher exists for")
    @SuppressWarnings("deprecation")
    private static void search(IndexSearcher searcher, Query query, UsedAtLeafStart collector) throws IOException {
        searcher.search(query, collector);
    }

    /** Counts hits and records what the breaker holds as each leaf starts, before that leaf's scorer is built. */
    private static final class UsedAtLeafStart extends SimpleCollector {
        private final TrackingCircuitBreaker breaker;
        private final List<Long> usedAtLeafStart = new ArrayList<>();
        private int hits;

        UsedAtLeafStart(TrackingCircuitBreaker breaker) {
            this.breaker = breaker;
        }

        @Override
        protected void doSetNextReader(LeafReaderContext context) {
            if (breaker != null) {
                usedAtLeafStart.add(breaker.getUsed());
            }
        }

        @Override
        public void setScorer(Scorable scorer) {}

        @Override
        public void collect(int doc) {
            hits++;
        }

        @Override
        public ScoreMode scoreMode() {
            return ScoreMode.COMPLETE_NO_SCORES;
        }
    }
}
