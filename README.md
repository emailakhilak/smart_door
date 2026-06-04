# AI-Powered Smart Door Accessibility Assistant for Visually Impaired Users

## Overview

The AI-Powered Smart Door Accessibility Assistant is an intelligent door monitoring system designed to help visually impaired individuals identify and understand who is standing outside their door.

Traditional smart doorbell systems provide video feeds that require visual interaction. This project enhances accessibility by converting visual information into meaningful voice-based descriptions, enabling visually impaired users to independently understand who is at their door and what is happening outside.

The system uses Computer Vision, Face Recognition, Object Detection, Visitor Tracking, and Text-to-Speech technologies to provide real-time spoken notifications about visitors.

---

## Problem Statement

Visually impaired individuals cannot effectively use conventional doorbell cameras because these systems rely primarily on visual interfaces.

This project aims to provide an AI-powered accessibility assistant that:

* Identifies known visitors
* Detects unknown visitors
* Tracks visitor history
* Detects visitor activities
* Recognizes carried objects
* Provides real-time voice announcements

This allows users to make informed decisions about whether to open the door without requiring assistance from others.

---

## Features

### Face Recognition

The system identifies registered visitors using facial recognition technology.

* Supports multiple images per visitor
* Uses FaceNet embeddings for accurate recognition
* Compares incoming faces against stored visitor data

Example:

> "Akhila is at the door."

---

### Unknown Visitor Detection

If a visitor cannot be matched with stored records, the system announces:

> "An unknown person is at the door."

---

### Visitor History Tracking

The assistant maintains a history of all detected visitors.

Stored information includes:

* First visit date
* Last visit date
* Total visit count

Example:

> "This visitor has been seen 12 times. Last seen on June 04, 2026."

---

### Activity Recognition

The system analyzes visitor behavior and generates contextual descriptions.

Examples:

* Standing
* Waiting
* Waving
* Holding an object

Example:

> "They are waving."

---

### Object Detection

YOLOv8 is used to identify objects carried by visitors.

Examples:

* Backpack
* Package
* Mobile Phone
* Laptop
* Handbag

Example:

> "The visitor appears to be holding a package."

---

### Voice-Based Accessibility

All generated descriptions are converted into speech using Text-to-Speech technology.

Example:

> "Akhila is at the door. They are standing and waiting. This visitor has been seen 12 times."

---

## Technologies Used

### Programming Language

* Python

### Computer Vision

* OpenCV

### Face Recognition

* DeepFace
* FaceNet

### Object Detection

* YOLOv8

### Database

* SQLite

### Numerical Computing

* NumPy

### Speech Output

* Text-to-Speech (TTS)

---

## System Architecture

```text
Camera Feed
     │
     ▼
Face Detection (OpenCV)
     │
     ▼
Face Embedding Generation (FaceNet)
     │
     ▼
Face Comparison
     │
     ├── Known Visitor
     │         │
     │         ▼
     │   Visitor History Lookup
     │
     └── Unknown Visitor
               │
               ▼
Object & Activity Detection (YOLOv8)
               │
               ▼
Description Generation
               │
               ▼
Voice Announcement
```

---

## Project Structure

```text
smart_door/
│
├── database/
│   ├── db_manager.py
│   └── smart_door.db
│
├── utils/
│   ├── face_recognition.py
│   ├── object_detection.py
│   ├── voice_assistant.py
│   └── description_generator.py
│
├── main.py
├── register_visitor.py
├── requirements.txt
├── README.md
├── yolov8n.pt
└── res10_300x300_ssd_iter_140000.caffemodel
```

---

## Database Design

### known_visitors

Stores registered visitors and their face embeddings.

| Field     | Description           |
| --------- | --------------------- |
| id        | Visitor ID            |
| name      | Visitor Name          |
| embedding | Face Embedding Vector |

---

### visit_history

Stores visitor visit records.

| Field         | Description      |
| ------------- | ---------------- |
| id            | Record ID        |
| visitor_label | Visitor Name     |
| first_seen    | First Visit Date |
| last_seen     | Last Visit Date  |
| visit_count   | Number of Visits |

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/emailakhilak/smart_door.git
```

### Navigate to Project Directory

```bash
cd smart_door
```

### Create Virtual Environment

```bash
python -m venv smart_door_env
```

### Activate Virtual Environment

#### Windows

```bash
smart_door_env\Scripts\activate
```

#### Linux / macOS

```bash
source smart_door_env/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Register a Visitor

Run:

```bash
python register_visitor.py
```

Provide:

* Visitor Name
* Multiple facial images

The system extracts facial embeddings and stores them in the database.

---

### Start the Smart Door Assistant

Run:

```bash
python main.py
```

The webcam starts monitoring visitors in real time.

---

## Workflow

### Step 1

The webcam captures live video.

### Step 2

OpenCV detects faces in the frame.

### Step 3

DeepFace generates FaceNet embeddings.

### Step 4

Embeddings are compared with registered visitors.

### Step 5

The visitor is identified as:

* Known Visitor
* Possible Match
* Unknown Visitor

### Step 6

YOLOv8 detects objects and activities.

### Step 7

A descriptive message is generated.

### Step 8

The message is converted into speech and announced to the user.

---

## Example Outputs

### Known Visitor

```text
Akhila is at the door.
They are standing and waiting.
This visitor has been seen 12 times.
Last seen on June 04, 2026.
```

---

### Unknown Visitor

```text
An unknown person is at the door.
They appear to be holding a package.
```

---

## Future Enhancements

* Mobile application integration
* Cloud-based visitor database
* Smart door lock integration
* Visitor image snapshots
* Delivery package recognition
* Emotion recognition
* Raspberry Pi deployment
* Real-time mobile notifications

---

## Impact

This project improves accessibility and independence for visually impaired individuals by transforming traditional visual door monitoring systems into intelligent voice-based assistants.

The solution combines Artificial Intelligence, Computer Vision, Accessibility Technology, and Human-Centered Design to create a safer and more inclusive smart home experience.

---

## Author

**Akhila K**

B.Tech – Artificial Intelligence and Machine Learning

AI/ML Enthusiast | Computer Vision | Accessibility Solutions

GitHub: https://github.com/emailakhilak/smart_door
