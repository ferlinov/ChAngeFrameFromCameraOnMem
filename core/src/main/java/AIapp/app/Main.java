package AIapp.app;

import AIapp.support.CameraService; 

public class Main{
    public static void main(String[] args){
        CameraService service = new CameraService();
        try {
            service.start();
            while (service.isRunning()) {
                Thread.sleep(1000);
            }
            
        } catch (Exception e) {
            System.err.println("Ошибка: " + e.getMessage());
            e.printStackTrace();
        } finally {
            service.stop();
        }
    }
}