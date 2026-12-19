"""auth.py - login tokens (JWT) and route protection."""
import os
from datetime import datetime, timedelta, timezone
from functools import wraps

import jwt
from flask import request, jsonify, g

SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-me")
TOKEN_HOURS = 8


def make_token(user):
    payload = {
        "sub": str(user["user_id"]),
        "username": user["username"],
        "role": user["role"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")


def current_user():
    """Decode the 'Authorization: Bearer <token>' header. Returns payload or None."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None
    try:
        return jwt.decode(header[7:], SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def login_required(roles=None):
    """Use as @login_required() or @login_required(roles=['admin'])."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            user = current_user()
            if user is None:
                return jsonify(error="Login required"), 401
            if roles and user["role"] not in roles:
                return jsonify(error="You do not have permission"), 403
            g.user = user
            return fn(*args, **kwargs)
        return wrapper
    return decorator
