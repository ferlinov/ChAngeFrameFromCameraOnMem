package AIapp.support;

public class GestureClassifier {
    
    public enum Gesture{
        NONE,
        OPEN_PALM,
        FIST,
        THUMBS_UP,
        VICTORY
    }

    public Gesture classify(float[][] lm){
        if(lm == null || lm.length < 21){
            return Gesture.NONE;
        }
        double ref = dist(lm[0],lm[9]);
        if(ref < 1e-6){
            return Gesture.NONE;
        }
        boolean index  = dist(lm[0], lm[8])  > dist(lm[0], lm[6]);
        boolean middle = dist(lm[0], lm[12]) > dist(lm[0], lm[10]);
        boolean ring   = dist(lm[0], lm[16]) > dist(lm[0], lm[14]);
        boolean pinky  = dist(lm[0], lm[20]) > dist(lm[0], lm[18]);
         int extended = (index ? 1 : 0) + (middle ? 1 : 0)
                     + (ring ? 1 : 0) + (pinky ? 1 : 0);

        if (extended == 4) return Gesture.OPEN_PALM;
        if (extended == 0) {
            // большой палец вверх: кончик (4) выше IP-сустава (2), и рука ориентирована вертикально
            boolean thumbUp = lm[4][1] < lm[2][1] && Math.abs(lm[4][0] - lm[2][0]) < ref;
            return thumbUp ? Gesture.THUMBS_UP : Gesture.FIST;
        }
        if (extended == 2 && index && middle && !ring && !pinky) return Gesture.VICTORY;

        return Gesture.NONE;
    }

    private static double dist(float[] a, float[] b){
        double dx = a[0] - b[0], dy = a[1] - b[1];
        return Math.sqrt(dx * dx + dy * dy);
    }
}
