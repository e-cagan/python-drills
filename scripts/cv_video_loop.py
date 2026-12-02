import cv2
import time


if __name__ == '__main__':
    # Define the video capturer and get it's properties for video writer
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video source.")
        exit()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Define the fourcc and video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter('checkpoints/output.mp4', fourcc=fourcc, fps=fps, frameSize=(width, height))
    if not writer.isOpened():
        print("Error: Could not open video writer.")
        exit()

    # Take the previous time to calculate fps
    prev_time = time.time()

    while True:
        # Read the frame
        ret, frame = cap.read()
        if not ret:
            print("Couldn't open the camera.")
            break

        # Calculate the real fps
        now = time.time()
        real_fps = 1.0 / (now - prev_time)
        prev_time = now

        # Write fps to the frame and show the frame
        cv2.putText(frame, f'FPS: {real_fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Frame', frame)

        # Write the frame to save as video
        writer.write(frame)

        # Add quitting option when pressed q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Free the pointers
    cap.release()
    writer.release()
    cv2.destroyAllWindows()