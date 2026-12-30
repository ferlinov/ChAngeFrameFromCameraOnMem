package AIapp.support;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_dnn.Net;

import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.opencv.global.opencv_core.*;
import static org.bytedeco.opencv.global.opencv_dnn.readNet;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

public class HandDetector {
    private static final int PALM = 192, HAND = 224;
    private static final float PALM_THRESHOLD = 0.5f, HAND_THRESHOLD = 0.8f;
    private static final Scalar BLACK = new Scalar(0, 0, 0, 0);

    private final Net palmNet, handNet;
    private final float[][] anchors = buildAnchors();

    public HandDetector(String palmModelPath, String handModelPath) {
        palmNet = readNet(palmModelPath);
        handNet = readNet(handModelPath);
    }

   
    public float[][] detect(Mat bgr) {
        Palm palm = detectPalm(bgr);
        return palm == null ? null : estimateHand(bgr, palm);
    }

    // ---------- 1. Детектор ладони ----------
    private static class Palm { double[] box; double[][] lm; }  

    private Palm detectPalm(Mat bgr) {
        int w = bgr.cols(), h = bgr.rows();
        double ratio = Math.min((double) PALM / h, (double) PALM / w);
        int rw = (int) (w * ratio), rh = (int) (h * ratio);
        int padW = PALM - rw, padH = PALM - rh;
        int left = padW / 2, top = padH / 2;

        Mat small = new Mat(), padded = new Mat(), rgb = new Mat();
        resize(bgr, small, new Size(rw, rh));
        copyMakeBorder(small, padded, top, padH - top, left, padW - left, BORDER_CONSTANT, BLACK);
        cvtColor(padded, rgb, COLOR_BGR2RGB);
        float padX = (int) (left / ratio), padY = (int) (top / ratio);

        palmNet.setInput(toBlob(rgb));
        MatVector outs = new MatVector();
        palmNet.forward(outs, palmNet.getUnconnectedOutLayersNames());

        float[] boxes = null, scores = null;
        for (long i = 0; i < outs.size(); i++) {
            Mat m = outs.get(i);
            if (m.total() == (long) anchors.length * 18) boxes = toArray(m);
            else if (m.total() == anchors.length) scores = toArray(m);
        }
        if (boxes == null || scores == null)
            throw new IllegalStateException("Выходы palm-модели не совпали с числом якорей (" + anchors.length + ")");

        int best = -1;
        float bestScore = PALM_THRESHOLD;
        for (int i = 0; i < scores.length; i++) {
            float s = 1f / (1f + (float) Math.exp(-scores[i]));   
            if (s > bestScore) { bestScore = s; best = i; }
        }
        if (best < 0) return null;  

        float scale = Math.max(w, h);
        int o = best * 18;
        float ax = anchors[best][0], ay = anchors[best][1];
        float cx = boxes[o] / PALM + ax, cy = boxes[o + 1] / PALM + ay;
        float bw = boxes[o + 2] / PALM, bh = boxes[o + 3] / PALM;

        Palm p = new Palm();
        p.box = new double[]{
                (cx - bw / 2) * scale - padX, (cy - bh / 2) * scale - padY,
                (cx + bw / 2) * scale - padX, (cy + bh / 2) * scale - padY};
        p.lm = new double[7][2];
        for (int k = 0; k < 7; k++) {
            p.lm[k][0] = (boxes[o + 4 + 2 * k] / PALM + ax) * scale - padX;
            p.lm[k][1] = (boxes[o + 5 + 2 * k] / PALM + ay) * scale - padY;
        }
        return p;
    }

    // ---------- 2. 21 точка руки ----------
    private float[][] estimateHand(Mat bgr, Palm palm) {
        Mat rgb = new Mat();
        cvtColor(bgr, rgb, COLOR_BGR2RGB);

        Crop c1 = cropAndPad(rgb, palm.box, 0.0, 4.0, true);
        if (c1 == null) return null;

        double[] p0 = {palm.lm[0][0] - c1.biasX, palm.lm[0][1] - c1.biasY};
        double[] p2 = {palm.lm[2][0] - c1.biasX, palm.lm[2][1] - c1.biasY};
        double rad = Math.PI / 2 - Math.atan2(-(p2[1] - p0[1]), p2[0] - p0[0]);
        rad -= 2 * Math.PI * Math.floor((rad + Math.PI) / (2 * Math.PI));
        double angle = Math.toDegrees(rad);

        double cx = ((c1.x1 - c1.biasX) + (c1.x2 - c1.biasX)) / 2.0;
        double cy = ((c1.y1 - c1.biasY) + (c1.y2 - c1.biasY)) / 2.0;
        Mat rot = getRotationMatrix2D(new Point2f((float) cx, (float) cy), angle, 1.0);
        Mat rotated = new Mat();
        warpAffine(c1.img, rotated, rot, c1.img.size());

        double al = Math.cos(rad), be = Math.sin(rad);
        double tx = (1 - al) * cx - be * cy, ty = be * cx + (1 - al) * cy;

        double minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
        for (double[] q : palm.lm) {
            double x = q[0] - c1.biasX, y = q[1] - c1.biasY;
            double rx = al * x + be * y + tx, ry = -be * x + al * y + ty;
            minX = Math.min(minX, rx); maxX = Math.max(maxX, rx);
            minY = Math.min(minY, ry); maxY = Math.max(maxY, ry);
        }
        Crop c2 = cropAndPad(rotated, new double[]{minX, minY, maxX, maxY}, -0.4, 3.0, false);
        if (c2 == null) return null;

        Mat hand = new Mat();
        resize(c2.img, hand, new Size(HAND, HAND), 0, 0, INTER_AREA);
        handNet.setInput(toBlob(hand));
        MatVector outs = new MatVector();
        handNet.forward(outs, handNet.getUnconnectedOutLayersNames());
        float[] lm = toArray(outs.get(0));
        float conf = toArray(outs.get(1))[0];
        if (conf < HAND_THRESHOLD) return null;

        double sf = Math.max((c2.x2 - c2.x1) / (double) HAND, (c2.y2 - c2.y1) / (double) HAND);
        double rcx = (c2.x1 + c2.x2) / 2.0, rcy = (c2.y1 + c2.y2) / 2.0;
        double ocx = al * (rcx - tx) - be * (rcy - ty);
        double ocy = be * (rcx - tx) + al * (rcy - ty);

        float[][] out = new float[21][2];
        for (int i = 0; i < 21; i++) {
            double lx = (lm[3 * i] - HAND / 2.0) * sf;
            double ly = (lm[3 * i + 1] - HAND / 2.0) * sf;
            out[i][0] = (float) (al * lx - be * ly + ocx + c1.biasX);
            out[i][1] = (float) (be * lx + al * ly + ocy + c1.biasY);
        }
        return out;
    }

    private static class Crop { Mat img; int x1, y1, x2, y2, biasX, biasY; }

    private static Crop cropAndPad(Mat image, double[] b, double shiftY, double enlarge, boolean forRotation) {
        double w = b[2] - b[0], h = b[3] - b[1];
        double cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2 + shiftY * h;
        int x1 = clamp((int) (cx - w * enlarge / 2), 0, image.cols());
        int x2 = clamp((int) (cx + w * enlarge / 2), 0, image.cols());
        int y1 = clamp((int) (cy - h * enlarge / 2), 0, image.rows());
        int y2 = clamp((int) (cy + h * enlarge / 2), 0, image.rows());
        int cw = x2 - x1, ch = y2 - y1;
        if (cw < 2 || ch < 2) return null;

        int side = forRotation ? (int) Math.hypot(cw, ch) : Math.max(cw, ch);
        int padW = side - cw, padH = side - ch;
        int left = padW / 2, top = padH / 2;

        Crop c = new Crop();
        c.img = new Mat();
        copyMakeBorder(new Mat(image, new Rect(x1, y1, cw, ch)), c.img,
                top, padH - top, left, padW - left, BORDER_CONSTANT, BLACK);
        c.x1 = x1; c.y1 = y1; c.x2 = x2; c.y2 = y2;
        c.biasX = x1 - left; c.biasY = y1 - top;
        return c;
    }

    private static int clamp(int v, int lo, int hi) { return Math.max(lo, Math.min(hi, v)); }
    private static Mat toBlob(Mat rgb) {
        Mat f = new Mat();
        rgb.convertTo(f, CV_32F, 1.0 / 255.0, 0.0);
        return f.reshape(1, 4, new int[]{1, f.rows(), f.cols(), 3});
    }

    private static float[] toArray(Mat m) {
        float[] a = new float[(int) m.total()];
        new FloatPointer(m.data()).get(a);
        return a;
    }

    private static float[][] buildAnchors() {
        List<float[]> a = new ArrayList<>();
        int[][] layers = {{24, 2}, {12, 6}};  
        for (int[] l : layers)
            for (int y = 0; y < l[0]; y++)
                for (int x = 0; x < l[0]; x++)
                    for (int k = 0; k < l[1]; k++)
                        a.add(new float[]{(x + 0.5f) / l[0], (y + 0.5f) / l[0]});
        return a.toArray(new float[0][]);
    }
}