/**
 * Distance metric interface and built-in vector distance implementations.
 */
public final class DistanceMetric {

    @FunctionalInterface
    public interface DistFn {
        float compute(float[] a, float[] b);
    }

    private DistanceMetric() {}

    public static float euclidean(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            float d = a[i] - b[i];
            sum += d * d;
        }
        return (float) Math.sqrt(sum);
    }

    public static float cosine(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        float dot = 0.0f;
        float na = 0.0f;
        float nb = 0.0f;
        for (int i = 0; i < n; i++) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if (na < 1e-9f || nb < 1e-9f) {
            return 1.0f;
        }
        return 1.0f - dot / (float) (Math.sqrt(na) * Math.sqrt(nb));
    }

    public static float manhattan(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    public static DistFn fromName(String metric) {
        if ("cosine".equals(metric)) {
            return DistanceMetric::cosine;
        }
        if ("manhattan".equals(metric)) {
            return DistanceMetric::manhattan;
        }
        return DistanceMetric::euclidean;
    }
}
