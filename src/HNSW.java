import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

/**
 * Hierarchical Navigable Small World (HNSW) multilayer graph index.
 */
public class HNSW {

    private static final class Node {
        final VectorItem item;
        final int maxLyr;
        final List<List<Integer>> nbrs;

        Node(VectorItem item, int maxLyr) {
            this.item = item;
            this.maxLyr = maxLyr;
            this.nbrs = new ArrayList<>(maxLyr + 1);
            for (int i = 0; i <= maxLyr; i++) {
                this.nbrs.add(new ArrayList<>());
            }
        }
    }

    public record NodeView(int id, String metadata, String category, int maxLyr) {}
    public record EdgeView(int src, int dst, int lyr) {}
    public record GraphInfo(
            int topLayer,
            int nodeCount,
            int[] nodesPerLayer,
            int[] edgesPerLayer,
            List<NodeView> nodes,
            List<EdgeView> edges) {}

    private final Map<Integer, Node> graph = new LinkedHashMap<>();
    private final int m;
    private final int m0;
    private final int efBuild;
    private final float mL;
    private final Random rng = new Random(42);
    private int topLayer = -1;
    private int entryPt = -1;

    public HNSW() {
        this(16, 200);
    }

    public HNSW(int m, int efBuild) {
        this.m = m;
        this.m0 = 2 * m;
        this.efBuild = efBuild;
        this.mL = 1.0f / (float) Math.log(m);
    }

    private int randLevel() {
        // Clamp away from 0 to avoid -log(0) = Infinity.
        double u = Math.max(rng.nextDouble(), 1e-9);
        return (int) Math.floor(-Math.log(u) * mL);
    }

    private List<DistId> searchLayer(
            float[] query, int ep, int ef, int lyr, DistanceMetric.DistFn dist) {
        Node epNode = graph.get(ep);
        if (epNode == null) {
            return List.of();
        }

        Set<Integer> visited = new HashSet<>();
        PriorityQueue<DistId> cands = new PriorityQueue<>();
        PriorityQueue<DistId> found = new PriorityQueue<>(Comparator.reverseOrder());

        float d0 = dist.compute(query, epNode.item.emb());
        visited.add(ep);
        cands.offer(new DistId(d0, ep));
        found.offer(new DistId(d0, ep));

        while (!cands.isEmpty()) {
            DistId curr = cands.poll();
            if (found.size() >= ef && curr.dist() > found.peek().dist()) {
                break;
            }
            Node cNode = graph.get(curr.id());
            if (cNode == null || lyr >= cNode.nbrs.size()) {
                continue;
            }
            for (int nid : cNode.nbrs.get(lyr)) {
                if (visited.contains(nid)) {
                    continue;
                }
                Node nNode = graph.get(nid);
                if (nNode == null) {
                    continue;
                }
                visited.add(nid);
                float nd = dist.compute(query, nNode.item.emb());
                if (found.size() < ef || nd < found.peek().dist()) {
                    cands.offer(new DistId(nd, nid));
                    found.offer(new DistId(nd, nid));
                    if (found.size() > ef) {
                        found.poll();
                    }
                }
            }
        }

        List<DistId> res = new ArrayList<>(found.size());
        while (!found.isEmpty()) {
            res.add(found.poll());
        }
        Collections.sort(res);
        return res;
    }

    private List<Integer> selectNbrs(List<DistId> cands, int maxM) {
        int limit = Math.min(cands.size(), maxM);
        List<Integer> res = new ArrayList<>(limit);
        for (int i = 0; i < limit; i++) {
            res.add(cands.get(i).id());
        }
        return res;
    }

    public void insert(VectorItem item, DistanceMetric.DistFn dist) {
        int id = item.id();
        int lvl = randLevel();
        Node newNode = new Node(item, lvl);
        graph.put(id, newNode);

        if (entryPt == -1) {
            entryPt = id;
            topLayer = lvl;
            return;
        }

        int ep = entryPt;
        for (int lc = topLayer; lc > lvl; lc--) {
            Node epNode = graph.get(ep);
            if (epNode != null && lc < epNode.nbrs.size()) {
                List<DistId> best = searchLayer(item.emb(), ep, 1, lc, dist);
                if (!best.isEmpty()) {
                    ep = best.get(0).id();
                }
            }
        }

        for (int lc = Math.min(topLayer, lvl); lc >= 0; lc--) {
            List<DistId> best = searchLayer(item.emb(), ep, efBuild, lc, dist);
            int maxM = (lc == 0) ? m0 : m;
            List<Integer> selected = selectNbrs(best, maxM);
            newNode.nbrs.set(lc, selected);

            for (int nid : selected) {
                Node nNode = graph.get(nid);
                if (nNode == null) {
                    continue;
                }
                while (nNode.nbrs.size() <= lc) {
                    nNode.nbrs.add(new ArrayList<>());
                }
                List<Integer> conn = nNode.nbrs.get(lc);
                conn.add(id);
                if (conn.size() > maxM) {
                    List<DistId> dists = new ArrayList<>(conn.size());
                    for (int cid : conn) {
                        Node cNode = graph.get(cid);
                        if (cNode != null) {
                            dists.add(new DistId(dist.compute(nNode.item.emb(), cNode.item.emb()), cid));
                        }
                    }
                    Collections.sort(dists);
                    conn.clear();
                    for (int i = 0; i < maxM && i < dists.size(); i++) {
                        conn.add(dists.get(i).id());
                    }
                }
            }

            if (!best.isEmpty()) {
                ep = best.get(0).id();
            }
        }

        if (lvl > topLayer) {
            topLayer = lvl;
            entryPt = id;
        }
    }

    public List<DistId> knn(float[] query, int k, int ef, DistanceMetric.DistFn dist) {
        if (entryPt == -1 || k <= 0) {
            return List.of();
        }
        int ep = entryPt;
        for (int lc = topLayer; lc > 0; lc--) {
            Node epNode = graph.get(ep);
            if (epNode != null && lc < epNode.nbrs.size()) {
                List<DistId> best = searchLayer(query, ep, 1, lc, dist);
                if (!best.isEmpty()) {
                    ep = best.get(0).id();
                }
            }
        }
        List<DistId> best = searchLayer(query, ep, Math.max(ef, k), 0, dist);
        if (best.size() > k) {
            return new ArrayList<>(best.subList(0, k));
        }
        return best;
    }

    public void remove(int id) {
        if (graph.remove(id) == null) {
            return;
        }
        for (Node nd : graph.values()) {
            for (List<Integer> layer : nd.nbrs) {
                layer.removeIf(nid -> nid == id);
            }
        }
        if (entryPt == id) {
            entryPt = -1;
            topLayer = -1;
            for (Map.Entry<Integer, Node> e : graph.entrySet()) {
                if (e.getValue().maxLyr > topLayer) {
                    topLayer = e.getValue().maxLyr;
                    entryPt = e.getKey();
                }
            }
        }
    }

    public GraphInfo getInfo() {
        int maxL = Math.max(topLayer + 1, 1);
        int[] nodesPerLayer = new int[maxL];
        int[] edgesPerLayer = new int[maxL];
        List<NodeView> nodes = new ArrayList<>(graph.size());
        List<EdgeView> edges = new ArrayList<>();

        for (Map.Entry<Integer, Node> entry : graph.entrySet()) {
            int id = entry.getKey();
            Node nd = entry.getValue();
            nodes.add(new NodeView(id, nd.item.metadata(), nd.item.category(), nd.maxLyr));
            for (int lc = 0; lc <= nd.maxLyr && lc < maxL; lc++) {
                nodesPerLayer[lc]++;
                if (lc < nd.nbrs.size()) {
                    for (int nid : nd.nbrs.get(lc)) {
                        if (id < nid) {
                            edgesPerLayer[lc]++;
                            edges.add(new EdgeView(id, nid, lc));
                        }
                    }
                }
            }
        }
        return new GraphInfo(topLayer, graph.size(), nodesPerLayer, edgesPerLayer, nodes, edges);
    }

    public int size() {
        return graph.size();
    }
}
