package AIapp.support;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;

import java.util.EnumMap;
import java.util.Map;

import static org.bytedeco.opencv.global.opencv_imgcodecs.imread;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;

public class MemeOverlay {

    private final Map<GestureClassifier.Gesture, Mat> memes = new EnumMap<>(GestureClassifier.Gesture.class);

    private final String memeDir;

    public MemeOverlay() {
        this("memes");   
    }

    public MemeOverlay(String memeDir) {
        this.memeDir = memeDir;
    }

    public Mat apply(Mat frame, GestureClassifier.Gesture gesture) {
        Mat meme = getMeme(gesture);
        if (meme == null) return frame;            

        Mat resized = new Mat();
        resize(meme, resized, new Size(frame.cols(), frame.rows()));  
        return resized;
    }


    private Mat getMeme(GestureClassifier.Gesture gesture) {
        if (gesture == GestureClassifier.Gesture.NONE) return null;

        if (!memes.containsKey(gesture)) {
            String fileName = switch (gesture) {
                case OPEN_PALM -> "open_palm.jpg";
                case FIST      -> "fist.jpg";
                case THUMBS_UP -> "thumbs_up.jpg";
                case VICTORY   -> "victory.jpg";
                case NONE      -> "";
            };
            Mat img = imread(memeDir + "/" + fileName);
            if (img.empty()) {
                System.err.println("Не найден мем: " + memeDir + "/" + fileName);
                memes.put(gesture, null);
                return null;
            }
            memes.put(gesture, img);
        }
        return memes.get(gesture);
    }
}