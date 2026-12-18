# SmartAttend – AI-Based Attendance and Classroom Analytics System

## 1. Project Overview

SmartAttend is an AI-powered attendance management system designed to automate the traditional classroom attendance process using Computer Vision and Facial Recognition technology.

The system captures classroom video through a camera, detects student faces using OpenCV, and identifies registered students using a facial recognition model. Once a student is successfully recognised, the system processes the recognition result and records attendance in a centralised database.

The platform provides dedicated dashboards for teachers and students, allowing teachers to manage attendance sessions and generate reports, while students can monitor their attendance records and receive notifications when their attendance falls below the required threshold.

The primary objective of SmartAttend is to reduce manual effort, improve attendance management, minimise proxy attendance, and provide meaningful insights into classroom attendance patterns.

---

## 2. Problem Statement

Traditional classroom attendance systems rely heavily on manual processes, which can be time-consuming and prone to human error.

Some common challenges include:

- Time consumed during manual attendance.
- Possibility of proxy attendance.
- Difficulty maintaining attendance records.
- Manual calculation of attendance percentages.
- Lack of real-time attendance monitoring.
- Difficulty identifying students with consistently low attendance.

SmartAttend addresses these challenges by introducing an automated facial recognition-based attendance system integrated with a web-based analytics platform.

---

## 3. Objectives

The main objectives of this project are:

1. To automate student attendance using facial recognition.
2. To detect and identify multiple students through a classroom camera.
3. To maintain attendance records in a centralised database.
4. To provide teachers with an attendance management dashboard.
5. To generate daily, weekly, monthly, and subject-wise attendance reports.
6. To calculate individual student attendance percentages.
7. To notify students when their attendance falls below a predefined threshold.
8. To analyse attendance patterns and identify students at risk of attendance shortages.

---

## 4. Proposed Methodology

The proposed system follows a modular approach consisting of the following phases.

### Phase 1: Student Registration

- The administrator registers students by entering their name, roll number, email, and class details.
- Student face images are collected with informed consent.
- Multiple face samples are captured under different lighting conditions and angles.
- The collected images are used to generate facial embeddings for identification.

### Phase 2: Face Detection

- The camera captures live classroom video.
- OpenCV processes the video frames.
- A face detection algorithm identifies human faces within each frame.
- Detected faces are extracted and prepared for recognition.

### Phase 3: Face Recognition

- The extracted face images are passed to a facial recognition model.
- The model generates facial embeddings.
- These embeddings are compared with the registered student embeddings.
- A similarity or distance threshold is used to determine whether a face matches a registered student.
- Unknown or low-confidence faces are marked for manual verification.

### Phase 4: Attendance Processing

- Recognised student IDs are sent to the Flask backend.
- The backend verifies whether an active attendance session exists.
- Duplicate attendance entries are prevented.
- Repeated observations across the session help reduce incorrect recognition.
- The attendance record is stored with the student ID, session ID, timestamp, and verification status.
- Teachers can review and correct records before finalising attendance.

### Phase 5: Database Management

The system uses a relational database to store and manage:

- Student information.
- Teacher information.
- Class and subject details.
- Attendance sessions.
- Individual attendance records.
- Notifications and attendance reports.

### Phase 6: Attendance Analytics

The system processes stored attendance records to generate:

- Daily attendance summaries.
- Weekly and monthly attendance reports.
- Student-wise attendance percentages.
- Subject-wise attendance statistics.
- Attendance trends and patterns.
- Lists of students with attendance shortages.

### Phase 7: Notification System

- The system calculates student attendance percentages.
- A configurable attendance threshold is defined.
- Students whose attendance falls below the threshold are flagged.
- Notifications are generated to inform students about their attendance status.

---

## 5. System Architecture

The system consists of three major layers.

### A. AI/ML Layer
Responsible for:
- Camera integration.
- Face detection.
- Facial feature extraction.
- Face recognition.
- Recognition confidence handling.

### B. Backend Layer
Responsible for:
- Flask REST API development.
- User authentication.
- Database connectivity.
- Attendance processing.
- Duplicate record prevention.
- Attendance calculations.
- Notification generation.

### C. Frontend Layer
Responsible for:
- Login and registration interfaces.
- Teacher dashboard.
- Student dashboard.
- Attendance session interface.
- Attendance reports.
- Analytics and visualisations.

### Overall Workflow

Camera Input → Face Detection → Face Recognition → Flask Backend → Database → Attendance Analytics → Web Dashboard.

---

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing and face detection |
| FaceNet / Face Recognition | Facial feature extraction and identification |
| Flask | Backend development and REST APIs |
| PostgreSQL / MySQL | Relational database |
| HTML | Webpage structure |
| CSS | User interface styling |
| JavaScript | Frontend functionality |
| Chart.js | Data visualisation |
| Git & GitHub | Version control and collaboration |
| VS Code | Development environment |

---

## 7. Project Modules

| Module | Description |
|---|---|
| Student Registration | Registers students and their facial data |
| Face Detection | Detects faces from camera frames |
| Face Recognition | Identifies registered students |
| Attendance Management | Records and manages attendance |
| Teacher Dashboard | Allows teachers to manage classes and attendance |
| Student Dashboard | Allows students to view attendance records |
| Analytics Module | Generates attendance statistics and reports |
| Notification Module | Alerts students about attendance shortages |

---

## 8. Team Contributions

This project is developed by a team of three members.

### Member 1 – AI/ML Developer
Responsibilities:
- Camera integration.
- Face detection using OpenCV.
- Face registration and embedding generation.
- Facial recognition implementation.
- Recognition accuracy evaluation.
- Integration of AI outputs with the backend.

### Member 2 – Backend and Database Developer
Responsibilities:
- Flask backend development.
- REST API implementation.
- Database design and integration.
- Student and teacher authentication.
- Attendance processing and storage.
- Attendance percentage calculations.
- Notification logic.

### Member 3 – Frontend and Analytics Developer
Responsibilities:
- Web interface development.
- Teacher dashboard.
- Student dashboard.
- Attendance reports and visualisations.
- Integration with backend APIs.
- User interface testing.

All members will collaborate during system integration, testing, documentation, and deployment.

---

## 9. Project Directory Structure

```text
SmartAttend/
│
├── ai_module/
│   ├── face_detection.py
│   ├── face_recognition.py
│   ├── face_registration.py
│   └── camera.py
│
├── backend/
│   ├── app.py
│   ├── routes/
│   ├── models/
│   ├── database.py
│   └── attendance.py
│
├── frontend/
│   ├── index.html
│   ├── dashboard.html
│   ├── css/
│   └── js/
│
├── database/
│   └── schema.sql
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 10. Installation and Setup

### Prerequisites

- Python 3.10 or compatible version supported by the selected libraries.
- pip package manager.
- PostgreSQL or MySQL.
- Git.
- Webcam or smartphone camera.
- Visual Studio Code (recommended).

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/SmartAttend.git
```

### Step 2: Navigate to the Project

```bash
cd SmartAttend
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure the Database

- Install and start PostgreSQL or MySQL.
- Create a database named `smartattend`.
- Configure database credentials using environment variables.
- Execute the SQL schema file.

### Step 6: Run the Application

Once the backend and AI modules are configured:

```bash
python backend/app.py
```

The application will be available locally at:

```text
http://127.0.0.1:5000
```

*Note: Installation commands and execution steps will be updated as the project implementation progresses.*

---

## 11. Expected Outcomes

The expected outcome is a functional web-based attendance management system that:

- Automatically detects and recognises registered students.
- Records classroom attendance.
- Prevents duplicate attendance records.
- Generates attendance reports.
- Provides student-wise and subject-wise analytics.
- Identifies students with low attendance.
- Provides separate interfaces for teachers and students.

---

## 12. Future Scope

The project can be enhanced with the following features:

- Real-time classroom occupancy monitoring.
- Advanced liveness detection.
- Multi-classroom and multi-institution support.
- Cloud-based deployment.
- Mobile application integration.
- Advanced attendance prediction.
- Email and SMS notifications.
- Integration with existing college management systems.

---

## 13. Privacy and Security 

Since the project processes biometric information, privacy and security are important considerations.

- Obtain informed consent before collecting facial data.
- Store facial embeddings securely.
- Restrict access to student information.
- Use authentication and role-based access control.
- Provide manual attendance verification and correction.
- Maintain audit logs for attendance modifications.
- Define appropriate data retention and deletion policies.

Facial recognition results should be treated as suggestions requiring verification rather than unquestionable proof of attendance.

---

## 14. Project Status

**Development Status:** In Progress

The project is currently under development. Individual modules will be implemented, tested, and integrated progressively.

---

## 15. Contributors

- shadab shaikh – AI/ML Development.
- kaif shaikh– Backend and Database Development .
- aamir kaadamtodi – Frontend and Analytics Development.

---

## 16. License

This project is developed for educational and academic purposes.
