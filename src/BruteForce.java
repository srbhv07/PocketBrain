import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Exact linear-scan k-NN baseline index.
 */
public class BruteForce {
    private final List<VectorItem> items = new ArrayList<>();

    public void insert(VectorItem item) {
        items.add(item);
    }

    public List<DistId> knn(float[] query, int k, DistanceMetric.DistFn dist) {
        if (k <= 0 || items.isEmpty()) {
            return List.of();
        }
        List<DistId> results = new ArrayList<>(items.size());
        for (VectorItem v : items) {
            results.add(new DistId(dist.compute(query, v.emb()), v.id()));
        }
        Collections.sort(results);
        if (results.size() > k) {
            return new ArrayList<>(results.subList(0, k));
        }
        return results;
    }

    public void remove(int id) {
        items.removeIf(v -> v.id() == id);
    }
}
