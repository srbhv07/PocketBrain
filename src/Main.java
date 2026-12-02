import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * PocketBrain HTTP Server & RAG Pipeline entry point.
 */
public class Main {

    private static final int DIMS = 16;
    private static final Pattern DELETE_DEMO_PATTERN = Pattern.compile("^/delete/(\\d+)$");
    private static final Pattern DELETE_DOC_PATTERN = Pattern.compile("^/doc/delete/(\\d+)$");

    public static void main(String[] args) throws IOException {
        int port = 8080;
        if (args.length > 0) {
            try {
                port = Integer.parseInt(args[0]);
            } catch (NumberFormatException ignored) {
            }
        }

        VectorDB db = new VectorDB(DIMS);
        DocumentDB docDB = new DocumentDB();
        OllamaClient ollama = new OllamaClient();

        loadDemo(db);

        boolean ollamaUp = ollama.isAvailable();
        System.out.println("=== PocketBrain Engine (Java) ===");
        System.out.println("http://localhost:" + port);
        System.out.println(db.size() + " demo vectors | " + DIMS + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp) {
            System.out.println("  embed model: " + ollama.embedModel + "  gen model: " + ollama.genModel);
        }

        HttpServer server;
        try {
            server = HttpServer.create(new InetSocketAddress("0.0.0.0", port), 0);
        } catch (java.net.BindException e) {
            System.err.println("ERROR: Port " + port + " is already in use. Run with another port, e.g.: java -cp out Main 8081");
            System.exit(1);
            return;
        }
        server.setExecutor(Executors.newVirtualThreadPerTaskExecutor());

        server.createContext("/", exchange -> {
            try {
                addCors(exchange);
                String method = exchange.getRequestMethod();
                if ("OPTIONS".equalsIgnoreCase(method)) {
                    exchange.sendResponseHeaders(204, -1);
                    return;
                }
                String path = exchange.getRequestURI().getPath();
                route(exchange, method, path, db, docDB, ollama);
            } catch (Exception e) {
                e.printStackTrace();
                sendJson(exchange, 500, "{\"error\":" + JsonUtil.quote(e.getMessage()) + "}");
            } finally {
                exchange.close();
            }
        });

        server.start();
    }

    private static void route(
            HttpExchange ex,
            String method,
            String path,
            VectorDB db,
            DocumentDB docDB,
            OllamaClient ollama) throws IOException {

        if ("GET".equalsIgnoreCase(method) && "/".equals(path)) {
            handleIndex(ex);
            return;
        }

        // ── DEMO VECTOR ENDPOINTS ─────────────────────────────────────────
        if ("GET".equalsIgnoreCase(method) && "/search".equals(path)) {
            handleSearch(ex, db);
            return;
        }
        if ("POST".equalsIgnoreCase(method) && "/insert".equals(path)) {
            handleInsert(ex, db);
            return;
        }
        if ("DELETE".equalsIgnoreCase(method)) {
            Matcher mDemo = DELETE_DEMO_PATTERN.matcher(path);
            if (mDemo.matches()) {
                int id = Integer.parseInt(mDemo.group(1));
                boolean ok = db.remove(id);
                sendJson(ex, 200, "{\"ok\":" + ok + "}");
                return;
            }
            Matcher mDoc = DELETE_DOC_PATTERN.matcher(path);
            if (mDoc.matches()) {
                int id = Integer.parseInt(mDoc.group(1));
                boolean ok = docDB.remove(id);
                sendJson(ex, 200, "{\"ok\":" + ok + "}");
                return;
            }
        }
        if ("GET".equalsIgnoreCase(method) && "/items".equals(path)) {
            handleItems(ex, db);
            return;
        }
        if ("GET".equalsIgnoreCase(method) && "/benchmark".equals(path)) {
            handleBenchmark(ex, db);
            return;
        }
        if ("GET".equalsIgnoreCase(method) && "/hnsw-info".equals(path)) {
            handleHnswInfo(ex, db);
            return;
        }

        // ── DOCUMENT + RAG ENDPOINTS ──────────────────────────────────────
        if ("POST".equalsIgnoreCase(method) && "/doc/insert".equals(path)) {
            handleDocInsert(ex, docDB, ollama);
            return;
        }
        if ("GET".equalsIgnoreCase(method) && "/doc/list".equals(path)) {
            handleDocList(ex, docDB);
            return;
        }
        if ("POST".equalsIgnoreCase(method) && "/doc/search".equals(path)) {
            handleDocSearch(ex, docDB, ollama);
            return;
        }
        if ("POST".equalsIgnoreCase(method) && "/doc/ask".equals(path)) {
            handleDocAsk(ex, docDB, ollama);
            return;
        }
        if ("GET".equalsIgnoreCase(method) && "/status".equals(path)) {
            handleStatus(ex, db, docDB, ollama);
            return;
        }
        if ("GET".equalsIgnoreCase(method) && "/stats".equals(path)) {
            handleStats(ex, db);
            return;
        }

        sendJson(ex, 404, "{\"error\":\"not found\"}");
    }

    private static void handleIndex(HttpExchange ex) throws IOException {
        Path htmlPath = Path.of("index.html");
        if (!Files.exists(htmlPath)) {
            htmlPath = Path.of("..", "index.html");
        }
        if (!Files.exists(htmlPath)) {
            byte[] msg = "index.html not found".getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(404, msg.length);
            ex.getResponseBody().write(msg);
            return;
        }
        byte[] bytes = Files.readAllBytes(htmlPath);
        ex.getResponseHeaders().set("Content-Type", "text/html; charset=utf-8");
        ex.sendResponseHeaders(200, bytes.length);
        ex.getResponseBody().write(bytes);
    }

    private static void handleSearch(HttpExchange ex, VectorDB db) throws IOException {
        Map<String, String> params = parseQuery(ex.getRequestURI().getRawQuery());
        float[] q = JsonUtil.parseCsvFloats(params.get("v"));
        if (q.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"need " + DIMS + "D vector\"}");
            return;
        }
        int k = parseIntOrDefault(params.get("k"), 5);
        String metric = nonEmptyOrDefault(params.get("metric"), "cosine");
        String algo = nonEmptyOrDefault(params.get("algo"), "hnsw");

        VectorDB.SearchOut out = db.search(q, k, metric, algo);
        StringBuilder sb = new StringBuilder();
        sb.append("{\"results\":[");
        for (int i = 0; i < out.hits().size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            VectorDB.Hit h = out.hits().get(i);
            sb.append("{\"id\":").append(h.id())
                    .append(",\"metadata\":").append(JsonUtil.quote(h.meta()))
                    .append(",\"category\":").append(JsonUtil.quote(h.cat()))
                    .append(",\"distance\":").append(JsonUtil.fmt(h.dist(), 6))
                    .append(",\"embedding\":").append(JsonUtil.vec(h.emb()))
                    .append('}');
        }
        sb.append("],\"latencyUs\":").append(out.us())
                .append(",\"algo\":").append(JsonUtil.quote(out.algo()))
                .append(",\"metric\":").append(JsonUtil.quote(out.metric()))
                .append('}');
        sendJson(ex, 200, sb.toString());
    }

    private static void handleInsert(HttpExchange ex, VectorDB db) throws IOException {
        Map<String, Object> body = JsonUtil.parseObject(readBody(ex));
        String meta = JsonUtil.getString(body, "metadata");
        String cat = JsonUtil.getString(body, "category");
        float[] emb = JsonUtil.getFloatArray(body, "embedding");
        if (meta.isEmpty() || emb.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"invalid body\"}");
            return;
        }
        int id = db.insert(meta, cat, emb, DistanceMetric.fromName("cosine"));
        sendJson(ex, 200, "{\"id\":" + id + "}");
    }

    private static void handleItems(HttpExchange ex, VectorDB db) throws IOException {
        List<VectorItem> items = db.all();
        StringBuilder sb = new StringBuilder();
        sb.append('[');
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            VectorItem v = items.get(i);
            sb.append("{\"id\":").append(v.id())
                    .append(",\"metadata\":").append(JsonUtil.quote(v.metadata()))
                    .append(",\"category\":").append(JsonUtil.quote(v.category()))
                    .append(",\"embedding\":").append(JsonUtil.vec(v.emb()))
                    .append('}');
        }
        sb.append(']');
        sendJson(ex, 200, sb.toString());
    }

    private static void handleBenchmark(HttpExchange ex, VectorDB db) throws IOException {
        Map<String, String> params = parseQuery(ex.getRequestURI().getRawQuery());
        float[] q = JsonUtil.parseCsvFloats(params.get("v"));
        if (q.length != DIMS) {
            sendJson(ex, 200, "{\"error\":\"need " + DIMS + "D vector\"}");
            return;
        }
        int k = parseIntOrDefault(params.get("k"), 5);
        String metric = nonEmptyOrDefault(params.get("metric"), "cosine");
        VectorDB.BenchOut b = db.benchmark(q, k, metric);
        sendJson(ex, 200,
                "{\"bruteforceUs\":" + b.bfUs()
                        + ",\"kdtreeUs\":" + b.kdUs()
                        + ",\"hnswUs\":" + b.hnswUs()
                        + ",\"itemCount\":" + b.n() + "}");
    }

    private static void handleHnswInfo(HttpExchange ex, VectorDB db) throws IOException {
        HNSW.GraphInfo gi = db.hnswInfo();
        StringBuilder sb = new StringBuilder();
        sb.append("{\"topLayer\":").append(gi.topLayer())
                .append(",\"nodeCount\":").append(gi.nodeCount())
                .append(",\"nodesPerLayer\":").append(JsonUtil.intArray(gi.nodesPerLayer()))
                .append(",\"edgesPerLayer\":").append(JsonUtil.intArray(gi.edgesPerLayer()))
                .append(",\"nodes\":[");
        for (int i = 0; i < gi.nodes().size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            HNSW.NodeView n = gi.nodes().get(i);
            sb.append("{\"id\":").append(n.id())
                    .append(",\"metadata\":").append(JsonUtil.quote(n.metadata()))
                    .append(",\"category\":").append(JsonUtil.quote(n.category()))
                    .append(",\"maxLyr\":").append(n.maxLyr())
                    .append('}');
        }
        sb.append("],\"edges\":[");
        for (int i = 0; i < gi.edges().size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            HNSW.EdgeView e = gi.edges().get(i);
            sb.append("{\"src\":").append(e.src())
                    .append(",\"dst\":").append(e.dst())
                    .append(",\"lyr\":").append(e.lyr())
                    .append('}');
        }
        sb.append("]}");
        sendJson(ex, 200, sb.toString());
    }

    private static void handleDocInsert(
            HttpExchange ex, DocumentDB docDB, OllamaClient ollama) throws IOException {
        Map<String, Object> body = JsonUtil.parseObject(readBody(ex));
        String title = JsonUtil.getString(body, "title");
        String text = JsonUtil.getString(body, "text");
        if (title.isEmpty() || text.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need title and text\"}");
            return;
        }

        List<String> chunks = DocumentDB.chunkText(text, 250, 30);
        List<Integer> ids = new ArrayList<>(chunks.size());

        for (int i = 0; i < chunks.size(); i++) {
            float[] emb = ollama.embed(chunks.get(i));
            if (emb.length == 0) {
                sendJson(ex, 200,
                        "{\"error\":\"Ollama unavailable. "
                                + "Install from https://ollama.com then run: "
                                + "ollama pull nomic-embed-text && ollama pull llama3.2\"}");
                return;
            }
            String chunkTitle = chunks.size() > 1
                    ? title + " [" + (i + 1) + "/" + chunks.size() + "]"
                    : title;
            ids.add(docDB.insert(chunkTitle, chunks.get(i), emb));
        }

        sendJson(ex, 200,
                "{\"ids\":" + JsonUtil.intList(ids)
                        + ",\"chunks\":" + chunks.size()
                        + ",\"dims\":" + docDB.getDims() + "}");
    }

    private static void handleDocList(HttpExchange ex, DocumentDB docDB) throws IOException {
        List<DocItem> docs = docDB.all();
        StringBuilder sb = new StringBuilder();
        sb.append('[');
        for (int i = 0; i < docs.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            DocItem doc = docs.get(i);
            String txt = doc.text();
            String preview = txt.length() > 120 ? txt.substring(0, 120) + "\u2026" : txt;
            String trimmed = txt.trim();
            int words = trimmed.isEmpty() ? 0 : trimmed.split("\\s+").length;
            sb.append("{\"id\":").append(doc.id())
                    .append(",\"title\":").append(JsonUtil.quote(doc.title()))
                    .append(",\"preview\":").append(JsonUtil.quote(preview))
                    .append(",\"words\":").append(words)
                    .append('}');
        }
        sb.append(']');
        sendJson(ex, 200, sb.toString());
    }

    private static void handleDocSearch(
            HttpExchange ex, DocumentDB docDB, OllamaClient ollama) throws IOException {
        Map<String, Object> body = JsonUtil.parseObject(readBody(ex));
        String question = JsonUtil.getString(body, "question");
        int k = JsonUtil.getInt(body, "k", 3);
        if (question.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need question\"}");
            return;
        }

        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) {
            sendJson(ex, 200, "{\"error\":\"Ollama unavailable\"}");
            return;
        }

        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);
        StringBuilder sb = new StringBuilder();
        sb.append("{\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            DocumentDB.DocHit hit = hits.get(i);
            sb.append("{\"id\":").append(hit.doc().id())
                    .append(",\"title\":").append(JsonUtil.quote(hit.doc().title()))
                    .append(",\"distance\":").append(JsonUtil.fmt(hit.dist(), 4))
                    .append('}');
        }
        sb.append("]}");
        sendJson(ex, 200, sb.toString());
    }

    private static void handleDocAsk(
            HttpExchange ex, DocumentDB docDB, OllamaClient ollama) throws IOException {
        Map<String, Object> body = JsonUtil.parseObject(readBody(ex));
        String question = JsonUtil.getString(body, "question");
        int k = JsonUtil.getInt(body, "k", 3);
        if (question.isEmpty()) {
            sendJson(ex, 200, "{\"error\":\"need question\"}");
            return;
        }

        float[] qEmb = ollama.embed(question);
        if (qEmb.length == 0) {
            sendJson(ex, 200, "{\"error\":\"Ollama unavailable\"}");
            return;
        }

        List<DocumentDB.DocHit> hits = docDB.search(qEmb, k);
        StringBuilder ctx = new StringBuilder();
        for (int i = 0; i < hits.size(); i++) {
            DocumentDB.DocHit hit = hits.get(i);
            ctx.append('[').append(i + 1).append("] ")
                    .append(hit.doc().title()).append(":\n")
                    .append(hit.doc().text()).append("\n\n");
        }

        String prompt = "You are a helpful assistant. Answer the user's question directly. "
                + "Use the provided context if it contains relevant information. "
                + "If it doesn't, just use your own general knowledge. "
                + "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like 'the context doesn't mention'. "
                + "Just answer the question naturally.\n\n"
                + "Context:\n" + ctx
                + "Question: " + question + "\n\n"
                + "Answer:";

        String answer = ollama.generate(prompt);
        StringBuilder sb = new StringBuilder();
        sb.append("{\"answer\":").append(JsonUtil.quote(answer))
                .append(",\"model\":").append(JsonUtil.quote(ollama.genModel))
                .append(",\"contexts\":[");
        for (int i = 0; i < hits.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            DocumentDB.DocHit hit = hits.get(i);
            sb.append("{\"id\":").append(hit.doc().id())
                    .append(",\"title\":").append(JsonUtil.quote(hit.doc().title()))
                    .append(",\"text\":").append(JsonUtil.quote(hit.doc().text()))
                    .append(",\"distance\":").append(JsonUtil.fmt(hit.dist(), 4))
                    .append('}');
        }
        sb.append("],\"docCount\":").append(docDB.size()).append('}');
        sendJson(ex, 200, sb.toString());
    }

    private static void handleStatus(
            HttpExchange ex, VectorDB db, DocumentDB docDB, OllamaClient ollama) throws IOException {
        boolean up = ollama.isAvailable();
        String json = "{\"ollamaAvailable\":" + up
                + ",\"embedModel\":" + JsonUtil.quote(ollama.embedModel)
                + ",\"genModel\":" + JsonUtil.quote(ollama.genModel)
                + ",\"docCount\":" + docDB.size()
                + ",\"docDims\":" + docDB.getDims()
                + ",\"demoDims\":" + DIMS
                + ",\"demoCount\":" + db.size() + "}";
        sendJson(ex, 200, json);
    }

    private static void handleStats(HttpExchange ex, VectorDB db) throws IOException {
        String json = "{\"count\":" + db.size()
                + ",\"dims\":" + DIMS
                + ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]"
                + ",\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}";
        sendJson(ex, 200, json);
    }

    // =====================================================================
    //  HTTP HELPERS
    // =====================================================================

    private static void addCors(HttpExchange ex) {
        Headers h = ex.getResponseHeaders();
        h.set("Access-Control-Allow-Origin", "*");
        h.set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        h.set("Access-Control-Allow-Headers", "Content-Type");
    }

    private static void sendJson(HttpExchange ex, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        ex.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        ex.sendResponseHeaders(status, bytes.length);
        ex.getResponseBody().write(bytes);
    }

    private static String readBody(HttpExchange ex) throws IOException {
        return new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
    }

    private static Map<String, String> parseQuery(String rawQuery) {
        Map<String, String> map = new HashMap<>();
        if (rawQuery == null || rawQuery.isEmpty()) {
            return map;
        }
        for (String pair : rawQuery.split("&")) {
            int idx = pair.indexOf('=');
            if (idx >= 0) {
                String k = URLDecoder.decode(pair.substring(0, idx), StandardCharsets.UTF_8);
                String v = URLDecoder.decode(pair.substring(idx + 1), StandardCharsets.UTF_8);
                map.put(k, v);
            } else if (!pair.isEmpty()) {
                map.put(URLDecoder.decode(pair, StandardCharsets.UTF_8), "");
            }
        }
        return map;
    }

    private static int parseIntOrDefault(String s, int def) {
        if (s == null || s.isEmpty()) {
            return def;
        }
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private static String nonEmptyOrDefault(String s, String def) {
        return (s == null || s.isEmpty()) ? def : s;
    }

    // =====================================================================
    //  DEMO DATA  (16D categorical vectors)
    // =====================================================================

    private static void loadDemo(VectorDB db) {
        DistanceMetric.DistFn dist = DistanceMetric.fromName("cosine");
        // Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
        db.insert("Linked List: nodes connected by pointers", "cs",
                new float[]{0.90f,0.85f,0.72f,0.68f,0.12f,0.08f,0.15f,0.10f,0.05f,0.08f,0.06f,0.09f,0.07f,0.11f,0.08f,0.06f}, dist);
        db.insert("Binary Search Tree: O(log n) search and insert", "cs",
                new float[]{0.88f,0.82f,0.78f,0.74f,0.15f,0.10f,0.08f,0.12f,0.06f,0.07f,0.08f,0.05f,0.09f,0.06f,0.07f,0.10f}, dist);
        db.insert("Dynamic Programming: memoization overlapping subproblems", "cs",
                new float[]{0.82f,0.76f,0.88f,0.80f,0.20f,0.18f,0.12f,0.09f,0.07f,0.06f,0.08f,0.07f,0.08f,0.09f,0.06f,0.07f}, dist);
        db.insert("Graph BFS and DFS: breadth and depth first traversal", "cs",
                new float[]{0.85f,0.80f,0.75f,0.82f,0.18f,0.14f,0.10f,0.08f,0.06f,0.09f,0.07f,0.06f,0.10f,0.08f,0.09f,0.07f}, dist);
        db.insert("Hash Table: O(1) lookup with collision chaining", "cs",
                new float[]{0.87f,0.78f,0.70f,0.76f,0.13f,0.11f,0.09f,0.14f,0.08f,0.07f,0.06f,0.08f,0.07f,0.10f,0.08f,0.09f}, dist);

        db.insert("Calculus: derivatives integrals and limits", "math",
                new float[]{0.12f,0.15f,0.18f,0.10f,0.91f,0.86f,0.78f,0.72f,0.08f,0.06f,0.07f,0.09f,0.07f,0.08f,0.06f,0.10f}, dist);
        db.insert("Linear Algebra: matrices eigenvalues eigenvectors", "math",
                new float[]{0.20f,0.18f,0.15f,0.12f,0.88f,0.90f,0.82f,0.76f,0.09f,0.07f,0.08f,0.06f,0.10f,0.07f,0.08f,0.09f}, dist);
        db.insert("Probability: distributions random variables Bayes theorem", "math",
                new float[]{0.15f,0.12f,0.20f,0.18f,0.84f,0.80f,0.88f,0.82f,0.07f,0.08f,0.06f,0.10f,0.09f,0.06f,0.09f,0.08f}, dist);
        db.insert("Number Theory: primes modular arithmetic RSA cryptography", "math",
                new float[]{0.22f,0.16f,0.14f,0.20f,0.80f,0.85f,0.76f,0.90f,0.08f,0.09f,0.07f,0.06f,0.08f,0.10f,0.07f,0.06f}, dist);
        db.insert("Combinatorics: permutations combinations generating functions", "math",
                new float[]{0.18f,0.20f,0.16f,0.14f,0.86f,0.78f,0.84f,0.80f,0.06f,0.07f,0.09f,0.08f,0.06f,0.09f,0.10f,0.07f}, dist);

        db.insert("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
                new float[]{0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.90f,0.86f,0.78f,0.72f,0.08f,0.06f,0.09f,0.07f}, dist);
        db.insert("Sushi: vinegared rice raw fish and nori rolls", "food",
                new float[]{0.06f,0.08f,0.07f,0.09f,0.09f,0.06f,0.08f,0.07f,0.86f,0.90f,0.82f,0.76f,0.07f,0.09f,0.06f,0.08f}, dist);
        db.insert("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
                new float[]{0.09f,0.07f,0.06f,0.08f,0.08f,0.09f,0.07f,0.06f,0.82f,0.78f,0.90f,0.84f,0.09f,0.07f,0.08f,0.06f}, dist);
        db.insert("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
                new float[]{0.07f,0.09f,0.08f,0.06f,0.06f,0.07f,0.09f,0.08f,0.78f,0.82f,0.86f,0.90f,0.06f,0.08f,0.07f,0.09f}, dist);
        db.insert("Croissant: laminated pastry with buttery flaky layers", "food",
                new float[]{0.06f,0.07f,0.10f,0.09f,0.10f,0.06f,0.07f,0.10f,0.85f,0.80f,0.76f,0.82f,0.09f,0.07f,0.10f,0.06f}, dist);

        db.insert("Basketball: fast-paced shooting dribbling slam dunks", "sports",
                new float[]{0.09f,0.07f,0.08f,0.10f,0.08f,0.09f,0.07f,0.06f,0.08f,0.07f,0.09f,0.06f,0.91f,0.85f,0.78f,0.72f}, dist);
        db.insert("Football: tackles touchdowns field goals and strategy", "sports",
                new float[]{0.07f,0.09f,0.06f,0.08f,0.09f,0.07f,0.10f,0.08f,0.07f,0.09f,0.08f,0.07f,0.87f,0.89f,0.82f,0.76f}, dist);
        db.insert("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
                new float[]{0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.09f,0.06f,0.07f,0.08f,0.83f,0.80f,0.88f,0.82f}, dist);
        db.insert("Chess: openings endgames tactics strategic board game", "sports",
                new float[]{0.25f,0.20f,0.22f,0.18f,0.22f,0.18f,0.20f,0.15f,0.06f,0.08f,0.07f,0.09f,0.80f,0.84f,0.78f,0.90f}, dist);
        db.insert("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
                new float[]{0.06f,0.08f,0.07f,0.09f,0.08f,0.06f,0.09f,0.07f,0.10f,0.08f,0.06f,0.07f,0.85f,0.82f,0.86f,0.80f}, dist);
    }
}
