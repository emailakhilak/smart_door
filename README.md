# 🔊 AI-Powered Smart Door Accessibility Assistant for Visually Impaired Users

## 📌 Overview

The **AI-Powered Smart Door Accessibility Assistant** is an intelligent assistive system designed to help visually impaired individuals identify visitors at their door without relying on screens or mobile applications.

Using **Face Recognition**, **Object Detection**, **Action Recognition**, and **Text-to-Speech (TTS)** technologies, the system analyzes visitors in real time and converts visual information into spoken audio announcements.

### Example Voice Output

> "Akhila is at the door. They are carrying a bottle. They appear to be knocking on the doorbell."

The entire interaction is voice-based, enabling greater independence, accessibility, and safety.

---

## 🚨 Problem Statement

Traditional smart doorbells and security cameras require users to visually inspect video feeds through screens or mobile apps. This creates accessibility challenges for visually impaired individuals who cannot independently determine:

* Who is at the door
* Whether the visitor is familiar or unknown
* What the visitor is carrying
* What action the visitor is performing

This project addresses that gap by providing an AI-powered voice assistant for door monitoring.

---

## 🎯 Objectives

* Recognize known visitors using facial recognition.
* Detect unknown visitors.
* Identify objects carried by visitors.
* Recognize visitor actions.
* Generate real-time voice announcements.
* Maintain visitor history records.
* Operate completely offline without requiring visual interaction.

---

## ✨ Features

### 👤 Face Recognition

* DeepFace + FaceNet based recognition.
* 128-dimensional facial embeddings.
* Top-K voting strategy for improved accuracy.
* Confidence-based visitor classification.

### 🎒 Object Detection

* YOLOv8 real-time object detection.
* Detects:

  * Bags
  * Bottles
  * Phones
  * Laptops
  * Umbrellas
  * Suitcases
* Announces only relevant objects.

### 🚶 Action Recognition

Detects visitor activities such as:

* Waving
* Knocking
* Pressing doorbell
* Talking on phone
* Holding objects
* Walking
* Walking away

### 🔊 Voice Assistance

* Real-time audio announcements.
* Offline Text-to-Speech using pyttsx3.
* No internet connection required.

### 📊 Visitor History

* Tracks visitor frequency.
* Stores first and last visit timestamps.
* Announces previous visit information.

### 🧠 Smart Announcement Logic

* Prevents repetitive announcements.
* Announces only when visitor status changes.
* Action confirmation mechanism reduces false triggers.

---

## 🏗️ System Architecture

```text
Visitor
   |
   v
Webcam Camera
   |
   v
Frame Processing
   |
   +------------------+
   |                  |
   v                  v
Face Recognition   Object Detection
   |                  |
   +--------+---------+
            |
            v
    Action Recognition
            |
            v
      Decision Engine
            |
            v
      Text Generation
            |
            v
      Text-to-Speech
            |
            v
         Speaker
            |
            v
Visually Impaired User
```

---

## ⚙️ Technology Stack

| Component            | Technology             |
| -------------------- | ---------------------- |
| Programming Language | Python 3.10            |
| Face Recognition     | DeepFace + FaceNet     |
| Face Detection       | OpenCV DNN             |
| Object Detection     | YOLOv8                 |
| Action Recognition   | OpenCV Motion Analysis |
| Database             | SQLite                 |
| Text-to-Speech       | pyttsx3                |
| Computer Vision      | OpenCV                 |

---

## 🔄 Working Process

### Step 1: Face Recognition

* Detect face using OpenCV DNN.
* Generate FaceNet embeddings.
* Compare against stored embeddings.
* Apply Top-K voting strategy.
* Classify visitor as Known, Possible Match, or Unknown.

### Step 2: Object Detection

* Process frame using YOLOv8.
* Detect and filter relevant objects.

### Step 3: Action Recognition

* Compare current frame with previous frames.
* Analyze motion patterns.
* Identify visitor actions.

### Step 4: Voice Announcement

* Combine identity, objects, and actions.
* Generate natural language output.
* Convert text to speech.

---

## 📝 Visitor Registration Workflow

1. Enter visitor name.
2. Capture face images.
3. Perform quality validation.
4. Generate FaceNet embeddings.
5. Store 30 embeddings per visitor.
6. Save visitor information to database.

Storing multiple embeddings improves recognition accuracy under different lighting conditions and viewing angles.

---

## 🗄️ Database Structure

### known_visitors

| Field     | Description       |
| --------- | ----------------- |
| id        | Unique Identifier |
| name      | Visitor Name      |
| embedding | FaceNet Embedding |

### visit_history

| Field         | Description       |
| ------------- | ----------------- |
| id            | Unique Identifier |
| visitor_label | Visitor Name      |
| first_seen    | First Visit       |
| last_seen     | Last Visit        |
| visit_count   | Total Visits      |

---

## 📸 Project Screenshots

Add screenshots here:

### Visitor Registration

![Registration Screenshot](images/registration.png)

### Face Recognition

![Face Recognition Screenshot](images/face_recognition.png)

### Object Detection

![Object Detection Screenshot](images/object_detection.png)

### Visitor History

![Visitor History Screenshot](images/history.png)

---

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/emailakhilak/smart_door.git
cd smart_door
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python main.py
```

---

## 📂 Project Structure

```text
smart_door/
│
├── main.py                          # Main application (runs the system)
├── register_visitor.py             # Visitor registration module
├── requirements.txt                # Project dependencies
├── .gitignore                      # Files to ignore in GitHub
│
├── database/
│   └── db_manager.py              # SQLite database handling (visitors + history)
│
├── utils/
│   ├── face_recognition.py        # Face detection + recognition logic
│   ├── object_detection.py        # YOLOv8 object detection
│   ├── action_recognition.py      # Visitor action detection logic
│   ├── voice_output.py            # Text-to-speech (pyttsx3)
│   └── visitor_history.py        # Visit tracking + logs
│
├── known_faces/                   # Stored face images / embeddings
│
├── models/                        # (Optional) YOLO / ML models
│
├── screenshots/                   # Project output images for README
│
└── smart_door_env/               # Virtual environment (DO NOT upload to GitHub)
```

---

## 📈 Future Enhancements

* Raspberry Pi deployment
* Smart doorbell hardware integration
* Mobile application support
* Cloud synchronization
* Voice command interaction
* Smart home integration
* Advanced deep-learning action recognition

---

## 🎯 Impact

This project demonstrates how Artificial Intelligence can improve accessibility and independence for visually impaired individuals. By converting visual information into meaningful spoken descriptions, the system enables users to safely and confidently interact with visitors without requiring visual assistance.

---

## 📜 License

This project is intended for educational, research, and accessibility-focused development purposes.
