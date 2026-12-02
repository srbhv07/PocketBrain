/**
 * Represents a vector entry stored in the demo VectorDB index.
 */
public record VectorItem(int id, String metadata, String category, float[] emb) {
}
