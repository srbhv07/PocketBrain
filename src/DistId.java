/**
 * Distance-ID pair returned by nearest-neighbor searches.
 */
public record DistId(float dist, int id) implements Comparable<DistId> {
    @Override
    public int compareTo(DistId other) {
        int cmp = Float.compare(this.dist, other.dist);
        return cmp != 0 ? cmp : Integer.compare(this.id, other.id);
    }
}
