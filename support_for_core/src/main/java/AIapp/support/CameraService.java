package AIapp.support;

import org.bytedeco.javacv.CanvasFrame;
import org.bytedeco.javacv.FFmpegFrameRecorder;
import org.bytedeco.javacv.Frame;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.ffmpeg.global.avcodec;
import org.bytedeco.ffmpeg.global.avutil;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Point;
import org.bytedeco.opencv.opencv_core.Scalar;
import static org.bytedeco.opencv.global.opencv_core.flip;
import static org.bytedeco.opencv.global.opencv_imgproc.circle;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

import javax.swing.*;
import java.util.concurrent.atomic.AtomicBoolean;

public class CameraService {
    private static final int CAMERA_INDEX = 0;
    private static final int FRAME_INTERVAL_MS = 40;
    private static final String VIRTUAL_CAMERA_NAME = "AI Camera";

    private OpenCVFrameGrabber realCamera;
    private FFmpegFrameRecorder virtualCamera;
    private CanvasFrame previewWindow;

    private final AtomicBoolean isRunning = new AtomicBoolean(false);
    private final OpenCVFrameConverter.ToMat converter = new OpenCVFrameConverter.ToMat();
    private final GestureClassifier classifier = new GestureClassifier();
    private final MemeOverlay overlay = new MemeOverlay();
    private final HandDetector handDetector = new HandDetector(
        "models/palm_detection_mediapipe_2023feb.onnx",
        "models/handpose_estimation_mediapipe_2023feb.onnx");
    private GestureClassifier.Gesture lastGesture = GestureClassifier.Gesture.NONE;
    private int gestureStreak = 0;
    private static final int HOLD_FRAMES = 5;
    private Thread captureThread;

    public void start() throws Exception {
    if (isRunning.get()) { System.out.println("Camera is already on"); return; }

    try {
        realCamera = new OpenCVFrameGrabber(CAMERA_INDEX);
        realCamera.start();

        Frame firstFrame = null;
        for (int i = 1; i <= 10 && firstFrame == null; i++) {
            firstFrame = realCamera.grab();
            System.out.println("try to read frame, attempt: " + i);
            if (firstFrame == null) Thread.sleep(100);
        }
        if (firstFrame == null) throw new RuntimeException("Failed to capture the first frame");

        int width = firstFrame.imageWidth, height = firstFrame.imageHeight;

        previewWindow = new CanvasFrame("AI Camera Preview");
        previewWindow.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        previewWindow.setCanvasSize(width, height);

        try {
            virtualCamera = new FFmpegFrameRecorder("video=" + VIRTUAL_CAMERA_NAME, width, height);
            virtualCamera.setFormat("dshow");
            virtualCamera.setVideoCodec(avcodec.AV_CODEC_ID_RAWVIDEO);
            virtualCamera.setPixelFormat(avutil.AV_PIX_FMT_BGR24);
            virtualCamera.setFrameRate(25);
            virtualCamera.start();
        } catch (Exception e) {
            System.err.println("Виртуальная камера недоступна: " + e.getMessage());
            virtualCamera = null;
        }

        isRunning.set(true);
        captureThread = new Thread(this::captureLoop);
        captureThread.setDaemon(true);
        captureThread.start();
    } catch (Exception e) {
        isRunning.set(true);   
        stop();
        throw e;
    }
    }

    private void captureLoop() {
        while (isRunning.get() && previewWindow.isVisible()) {
            try {
                Frame frame = realCamera.grab();

                if (frame == null) {
                    System.out.println("Failed to grab frame, skipping...");
                    Thread.sleep(FRAME_INTERVAL_MS);
                    continue;
                }
                Mat mat = converter.convert(frame);
                flip(mat, mat, 1);                                

                float[][] landmarks = handDetector.detect(mat);     

  
                if (landmarks != null)
                    for (float[] p : landmarks)
                        circle(mat, new Point((int) p[0], (int) p[1]), 4, new Scalar(0, 255, 0, 0), -1, 8, 0);

             GestureClassifier.Gesture g = landmarks == null
                    ? GestureClassifier.Gesture.NONE
                    : classifier.classify(landmarks);

            gestureStreak = (g == lastGesture) ? gestureStreak + 1 : 1;
            lastGesture = g;
            GestureClassifier.Gesture active =
                    gestureStreak >= HOLD_FRAMES ? g : GestureClassifier.Gesture.NONE;

            Frame out = converter.convert(overlay.apply(mat, active));
            if (virtualCamera != null) virtualCamera.record(out);
            previewWindow.showImage(out);

                Thread.sleep(FRAME_INTERVAL_MS);

            } catch (Exception e) {
                e.printStackTrace();
                System.out.println("Error: " + e.getMessage());
                break;
            }
        }
        stop();
    }

    public void stop() {
        if (!isRunning.get()) {
            System.out.println("the layer has already been stopped");
            return;
        }
        
        isRunning.set(false);
        
        if (previewWindow != null) {
            previewWindow.dispose();
            previewWindow = null;
        }
        
        if (virtualCamera != null) {
            try {
                virtualCamera.stop();
                virtualCamera.release();
                System.out.println("Виртуальная камера остановлена");
            } catch (Exception e) {
                System.err.println("Error when stopping the virtual camera: " + e.getMessage());
            }
        }

        if (realCamera != null) {
            try {
                realCamera.stop();
                realCamera.release();
                System.out.println("Реальная камера остановлена");
            } catch (Exception e) {
                System.err.println("Error when stopping the real camera: " + e.getMessage());
            }
        }

        if (captureThread != null) {
            try {
                if (Thread.currentThread() != captureThread) captureThread.join(2000);
            } catch (InterruptedException e) {
                System.err.println(e.getMessage());
                Thread.currentThread().interrupt();
            }
        }

        System.out.println("CameraService полностью остановлен");
    }

    public boolean isRunning() {
        return isRunning.get();
    }
}