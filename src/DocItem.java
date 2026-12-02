/**
 * Represents a document chunk and its embedding stored in DocumentDB.
 */
public record DocItem(int id, String title, String text, float[] emb) {
}
