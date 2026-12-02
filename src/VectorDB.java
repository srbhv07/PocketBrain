import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Thread-safe demo Vector Database wrapping BruteForce, KDTree, and HNSW indexes.
 */
public class VectorDB {

    public record Hit(int id, String meta, String cat, float[] emb, float dist) {}
    public record SearchOut(List<Hit> hits, long us, String algo, String metric) {}
    public record BenchOut(long bfUs, long kdUs, long hnswUs, int n) {}

    private final Map<Integer, VectorItem> store = new LinkedHashMap<>();
    private final BruteForce bf = new BruteForce();
    private final KDTree kdt;
    private final HNSW hnsw = new HNSW(16, 200);
    private final int dims;
    private int nextId = 1;

    public VectorDB(int dims) {
        this.dims = dims;
        this.kdt = new KDTree(dims);
    }

    public int getDims() {
        return dims;
    }

    public synchronized int insert(
            String meta, String cat, float[] emb, DistanceMetric.DistFn dist) {
        VectorItem item = new VectorItem(nextId++, meta, cat, emb);
        store.put(item.id(), item);
        bf.insert(item);
        kdt.insert(item);
        hnsw.insert(item, dist);
        return item.id();
    }

    public synchronized boolean remove(int id) {
        if (store.remove(id) == null) {
            return false;
        }
        bf.remove(id);
        hnsw.remove(id);
        kdt.rebuild(store.values());
        return true;
    }

    public synchronized SearchOut search(float[] query, int k, String metric, String algo) {
        DistanceMetric.DistFn dfn = DistanceMetric.fromName(metric);
        long t0 = System.nanoTime();

        List<DistId> raw;
        if ("bruteforce".equals(algo)) {
            raw = bf.knn(query, k, dfn);
        } else if ("kdtree".equals(algo)) {
            raw = kdt.knn(query, k, dfn);
        } else {
            raw = hnsw.knn(query, k, 50, dfn);
        }

        long us = (System.nanoTime() - t0) / 1000L;
        List<Hit> hits = new ArrayList<>(raw.size());
        for (DistId r : raw) {
            VectorItem item = store.get(r.id());
            if (item != null) {
                hits.add(new Hit(item.id(), item.metadata(), item.category(), item.emb(), r.dist()));
            }
        }
        return new SearchOut(hits, us, algo, metric);
    }

    public synchronized BenchOut benchmark(float[] query, int k, String metric) {
        DistanceMetric.DistFn dfn = DistanceMetric.fromName(metric);

        long t0 = System.nanoTime();
        bf.knn(query, k, dfn);
        long bfUs = (System.nanoTime() - t0) / 1000L;

        long t1 = System.nanoTime();
        kdt.knn(query, k, dfn);
        long kdUs = (System.nanoTime() - t1) / 1000L;

        long t2 = System.nanoTime();
        hnsw.knn(query, k, 50, dfn);
        long hnswUs = (System.nanoTime() - t2) / 1000L;

        return new BenchOut(bfUs, kdUs, hnswUs, store.size());
    }

    public synchronized List<VectorItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized HNSW.GraphInfo hnswInfo() {
        return hnsw.getInfo();
    }

    public synchronized int size() {
        return store.size();
    }
}
