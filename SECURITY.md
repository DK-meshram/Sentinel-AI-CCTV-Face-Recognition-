# Security Policy

## Reporting a vulnerability

If you find a security issue in this project, please don't open a public GitHub issue.

Email me directly at **codexh.dinesh3005@gmail.com** with:
- What the vulnerability is
- How to reproduce it
- What impact it could have

I'll respond within 48 hours and work on a fix as soon as possible.

## How the system handles sensitive data

**Face data**
Faces are never stored as images inside the recognition database. Only 512-dimensional numerical vectors (embeddings) are stored in `known_faces.pkl`. These numbers cannot be converted back into a face image.

**Credentials**
All passwords and API keys go in `.env` which is excluded from git via `.gitignore`. Gmail uses App Passwords — not your main account password.

**Database**
All SQL queries use parameterized statements. No raw string interpolation.

**Authentication**
Every API endpoint requires an active login session. Passwords are hashed using PBKDF2-SHA256 via werkzeug.

## Known limitations

- No anti-spoofing yet — a printed photo can currently fool the system (planned for a future update)
- The MJPEG video stream should be served over HTTPS in production
- This is a student project — not recommended for production security use without further hardening
