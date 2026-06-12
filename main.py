from face_monitor import FaceMonitor
from gui import FaceMonitorGUI

def main():
    face_monitor = FaceMonitor()
    gui = FaceMonitorGUI(face_monitor)
    gui.run()

if __name__ == "__main__":
    main()