import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Thread-safe HNSW document database for real Ollama embeddings and text chunking.
 */
public class DocumentDB {

    public record DocHit(float dist, DocItem doc) {}

    private final Map<Integer, DocItem> store = new LinkedHashMap<>();
    private final HNSW hnsw = new HNSW(16, 200);
    private final BruteForce bf = new BruteForce();
    private int nextId = 1;
    private int dims = 0;

    public static List<String> chunkText(String text, int chunkWords, int overlapWords) {
        if (text == null) {
            return List.of();
        }
        String trimmed = text.trim();
        if (trimmed.isEmpty()) {
            return List.of();
        }
        String[] words = trimmed.split("\\s+");
        if (words.length <= chunkWords) {
            return List.of(text);
        }

        List<String> chunks = new ArrayList<>();
        int step = Math.max(1, chunkWords - overlapWords);
        for (int i = 0; i < words.length; i += step) {
            int end = Math.min(i + chunkWords, words.length);
            StringBuilder sb = new StringBuilder();
            for (int j = i; j < end; j++) {
                if (j > i) {
                    sb.append(' ');
                }
                sb.append(words[j]);
            }
            chunks.add(sb.toString());
            if (end == words.length) {
                break;
            }
        }
        return chunks;
    }

    public synchronized int insert(String title, String text, float[] emb) {
        if (dims == 0) {
            dims = emb.length;
        }
        DocItem item = new DocItem(nextId++, title, text, emb);
        store.put(item.id(), item);
        VectorItem vi = new VectorItem(item.id(), title, "doc", emb);
        hnsw.insert(vi, DistanceMetric::cosine);
        bf.insert(vi);
        return item.id();
    }

    public synchronized List<DocHit> search(float[] query, int k) {
        return search(query, k, 0.7f);
    }

    public synchronized List<DocHit> search(float[] query, int k, float maxDist) {
        if (store.isEmpty() || k <= 0) {
            return List.of();
        }
        List<DistId> raw = (store.size() < 10)
                ? bf.knn(query, k, DistanceMetric::cosine)
                : hnsw.knn(query, k, 50, DistanceMetric::cosine);

        List<DocHit> out = new ArrayList<>();
        for (DistId r : raw) {
            DocItem doc = store.get(r.id());
            if (doc != null && r.dist() <= maxDist) {
                out.add(new DocHit(r.dist(), doc));
            }
        }
        return out;
    }

    public synchronized boolean remove(int id) {
        if (store.remove(id) == null) {
            return false;
        }
        hnsw.remove(id);
        bf.remove(id);
        return true;
    }

    public synchronized List<DocItem> all() {
        return new ArrayList<>(store.values());
    }

    public synchronized int size() {
        return store.size();
    }

    public synchronized int getDims() {
        return dims;
    }
}
