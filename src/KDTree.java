import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

/**
 * Axis-aligned KD-Tree spatial index for k-NN vector search.
 */
public class KDTree {

    private static final class KDNode {
        final VectorItem item;
        KDNode left;
        KDNode right;

        KDNode(VectorItem item) {
            this.item = item;
        }
    }

    private KDNode root;
    private final int dims;

    public KDTree(int dims) {
        this.dims = dims;
    }

    public void insert(VectorItem item) {
        root = insertNode(root, item, 0);
    }

    private KDNode insertNode(KDNode node, VectorItem item, int depth) {
        if (node == null) {
            return new KDNode(item);
        }
        int axis = depth % dims;
        if (item.emb()[axis] < node.item.emb()[axis]) {
            node.left = insertNode(node.left, item, depth + 1);
        } else {
            node.right = insertNode(node.right, item, depth + 1);
        }
        return node;
    }

    public List<DistId> knn(float[] query, int k, DistanceMetric.DistFn dist) {
        if (root == null || k <= 0) {
            return List.of();
        }
        // Max-heap keeps the k closest points seen so far with the worst candidate on top.
        PriorityQueue<DistId> heap = new PriorityQueue<>(Comparator.reverseOrder());
        search(root, query, k, 0, dist, heap);

        List<DistId> results = new ArrayList<>(heap.size());
        while (!heap.isEmpty()) {
            results.add(heap.poll());
        }
        Collections.sort(results);
        return results;
    }

    private void search(
            KDNode node,
            float[] query,
            int k,
            int depth,
            DistanceMetric.DistFn dist,
            PriorityQueue<DistId> heap) {
        if (node == null) {
            return;
        }
        float d = dist.compute(query, node.item.emb());
        if (heap.size() < k || d < heap.peek().dist()) {
            heap.offer(new DistId(d, node.item.id()));
            if (heap.size() > k) {
                heap.poll();
            }
        }

        int axis = depth % dims;
        float diff = query[axis] - node.item.emb()[axis];
        KDNode closer = diff < 0 ? node.left : node.right;
        KDNode farther = diff < 0 ? node.right : node.left;

        search(closer, query, k, depth + 1, dist, heap);
        if (heap.size() < k || Math.abs(diff) < heap.peek().dist()) {
            search(farther, query, k, depth + 1, dist, heap);
        }
    }

    public void rebuild(Collection<VectorItem> items) {
        root = null;
        for (VectorItem item : items) {
            insert(item);
        }
    }
}
