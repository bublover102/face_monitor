import cv2
import os
import time
import pickle
import numpy as np

class FaceMonitor:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.is_monitoring = False
        self.is_recording = False
        self.stranger_detected = False
        self.stranger_start_time = 0
        self.video_writer = None
        self.cap = None
        self.output_dir = "recordings"
        self.face_data_file = "face_data.pkl"
        self.camera_index = 0
        
        self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.load_face_data()
    
    def load_face_data(self):
        if os.path.exists(self.face_data_file):
            try:
                with open(self.face_data_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_names = data['names']
                model_file = self.face_data_file.replace('.pkl', '_model.xml')
                if os.path.exists(model_file):
                    self.face_recognizer.read(model_file)
            except:
                pass
    
    def save_face_data(self):
        data = {
            'names': self.known_face_names
        }
        with open(self.face_data_file, 'wb') as f:
            pickle.dump(data, f)
        model_file = self.face_data_file.replace('.pkl', '_model.xml')
        if len(self.known_face_names) > 0:
            self.face_recognizer.write(model_file)
    
    def capture_and_add_face(self, name):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            for i in range(3):
                if i != self.camera_index:
                    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                    if cap.isOpened():
                        self.camera_index = i
                        break
                    cap.release()
            else:
                return False, "无法打开摄像头"
        
        face_samples = []
        labels = []
        label_id = len(self.known_face_names)
        
        cv2.namedWindow("正在录入", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("正在录入", 640, 480)
        
        screen_width = 1920
        screen_height = 1080
        window_width = 640
        window_height = 480
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        cv2.moveWindow("正在录入", x, y)
        
        while len(face_samples) < 20:
            ret, frame = cap.read()
            if not ret:
                cap.release()
                cv2.destroyWindow("人脸录入")
                return False, "无法读取摄像头画面"
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (100, 100))
                face_samples.append(face_roi)
                labels.append(label_id)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            cv2.putText(frame, f"采集人脸: {len(face_samples)}/20", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("人脸录入", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                cv2.destroyWindow("人脸录入")
                return False, "已取消"
        
        cap.release()
        cv2.destroyWindow("人脸录入")
        
        if len(self.known_face_names) > 0:
            self.face_recognizer.update(face_samples, np.array(labels))
        else:
            self.face_recognizer.train(face_samples, np.array(labels))
        
        self.known_face_names.append(name)
        self.save_face_data()
        
        return True, f"人脸录入成功，共采集{len(face_samples)}张样本"
    
    def start_recording(self, frame):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(self.output_dir, f"recording_{timestamp}.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        height, width = frame.shape[:2]
        self.video_writer = cv2.VideoWriter(video_path, fourcc, 20.0, (width, height))
        self.is_recording = True
        print(f"开始录像: {video_path}")
    
    def stop_recording(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            self.is_recording = False
            print("停止录像")
    
    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        current_time = time.time()
        is_known_face = False
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            
            name = "陌生人"
            if len(self.known_face_names) > 0:
                try:
                    label, confidence = self.face_recognizer.predict(face_roi)
                    if confidence < 80:
                        name = self.known_face_names[label]
                        is_known_face = True
                        self.stranger_detected = False
                except:
                    pass
            
            cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        
        if not is_known_face and len(faces) > 0:
            if not self.stranger_detected:
                self.stranger_detected = True
                self.stranger_start_time = current_time
            
            cv2.putText(frame, "Who are you?", (frame.shape[1]//2 - 70, frame.shape[0]//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            
            elapsed_time = current_time - self.stranger_start_time
            countdown = max(0, int(5 - elapsed_time))
            
            cv2.putText(frame, f"Recording in: {countdown}s", (frame.shape[1]//2 - 90, frame.shape[0]//2 + 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2)
            
            if elapsed_time >= 5 and not self.is_recording:
                self.start_recording(frame)
            
            if self.is_recording:
                self.video_writer.write(frame)
                cv2.putText(frame, "Recording...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if self.stranger_detected:
                self.stranger_detected = False
            
            if self.is_recording:
                self.stop_recording()
        
        return frame, is_known_face
    
    def start_monitoring(self):
        self.is_monitoring = True
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            self.is_monitoring = False
            return False, "无法打开摄像头"
        
        while self.is_monitoring:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame, _ = self.process_frame(frame)
            cv2.imshow("正在监控", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.stop_recording()
        if self.cap:
            self.cap.release()
        cv2.destroyWindow("人脸监控")
        self.is_monitoring = False
        return True, "监控已停止"
    
    def stop_monitoring(self):
        self.is_monitoring = False
    
    def get_known_faces(self):
        return self.known_face_names
    
    def remove_face(self, name):
        if name in self.known_face_names:
            index = self.known_face_names.index(name)
            self.known_face_names.remove(name)
            self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.save_face_data()
            return True, f"已删除人脸: {name}"
        return False, f"未找到人脸: {name}"
    
    def clear_faces(self):
        self.known_face_names = []
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.save_face_data()