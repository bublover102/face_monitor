import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import threading
import cv2
from PIL import Image, ImageTk
import os

class FaceMonitorGUI:
    def __init__(self, face_monitor):
        self.face_monitor = face_monitor
        self.root = tk.Tk()
        self.root.title("人脸监控系统")
        
        window_width = 800
        window_height = 600
        
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        
        icon_path = os.path.join(os.path.dirname(__file__), 'icon.ico')
        if os.path.exists(icon_path):
            self.root.iconbitmap(icon_path)
        
        self.video_label = ttk.Label(self.root)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        self.control_frame = ttk.Frame(self.root)
        self.control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.status_label = ttk.Label(self.control_frame, text="状态: 未监控", font=('Arial', 12))
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        self.add_face_btn = ttk.Button(self.control_frame, text="录入人脸", command=self.add_face)
        self.add_face_btn.pack(side=tk.LEFT, padx=10)
        
        self.start_btn = ttk.Button(self.control_frame, text="开始监控", command=self.start_monitoring)
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.stop_btn = ttk.Button(self.control_frame, text="停止监控", command=self.stop_monitoring, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=10)
        
        self.face_list_btn = ttk.Button(self.control_frame, text="已录入人脸", command=self.show_face_list)
        self.face_list_btn.pack(side=tk.LEFT, padx=10)
        
        self.delete_face_btn = ttk.Button(self.control_frame, text="删除人脸", command=self.delete_face)
        self.delete_face_btn.pack(side=tk.LEFT, padx=10)
        
        self.cap = None
        self.is_running = False
        self.delay = 15
    
    def add_face(self):
        name = simpledialog.askstring("录入人脸", "请输入人脸名称（录入自己请输入'我'）：")
        if name:
            success, msg = self.face_monitor.capture_and_add_face(name)
            if success:
                messagebox.showinfo("成功", msg)
            else:
                messagebox.showerror("失败", msg)
    
    def start_monitoring(self):
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.add_face_btn.config(state=tk.DISABLED)
        self.status_label.config(text="状态: 监控中")
        
        self.is_running = True
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开摄像头")
            self.stop_monitoring()
            return
        
        self.update_frame()
    
    def update_frame(self):
        if not self.is_running:
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame, is_me = self.face_monitor.process_frame(frame)
            
            if self.face_monitor.is_recording:
                self.status_label.config(text="状态: 录像中...")
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)
        
        self.root.after(self.delay, self.update_frame)
    
    def stop_monitoring(self):
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.add_face_btn.config(state=tk.NORMAL)
        self.status_label.config(text="状态: 未监控")
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.video_label.config(image='')
        self.face_monitor.stop_monitoring()
    
    def show_face_list(self):
        faces = self.face_monitor.get_known_faces()
        if faces:
            face_list = "\n".join(f"- {face}" for face in faces)
            messagebox.showinfo("已录入人脸", face_list)
        else:
            messagebox.showinfo("已录入人脸", "暂无录入的人脸")
    
    def delete_face(self):
        faces = self.face_monitor.get_known_faces()
        if not faces:
            messagebox.showinfo("删除人脸", "暂无录入的人脸")
            return
        
        delete_window = tk.Toplevel(self.root)
        delete_window.title("删除人脸")
        delete_window.geometry("300x180")
        
        ttk.Label(delete_window, text="选择要删除的人脸：").pack(pady=10)
        
        selected_face = tk.StringVar(delete_window)
        selected_face.set(faces[0])
        
        face_combobox = ttk.Combobox(delete_window, textvariable=selected_face, values=faces, state="readonly")
        face_combobox.pack(pady=5, padx=20, fill=tk.X)
        
        ttk.Label(delete_window, text="或输入人脸名称：").pack(pady=5)
        name_entry = ttk.Entry(delete_window)
        name_entry.pack(pady=5, padx=20, fill=tk.X)
        
        def confirm_delete():
            name = name_entry.get().strip()
            if not name:
                name = selected_face.get()
            
            if name:
                success, msg = self.face_monitor.remove_face(name)
                if success:
                    messagebox.showinfo("成功", msg)
                    delete_window.destroy()
                else:
                    messagebox.showerror("失败", msg)
        
        ttk.Button(delete_window, text="删除", command=confirm_delete).pack(pady=10)
    
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()
    
    def on_close(self):
        self.stop_monitoring()
        self.root.destroy()