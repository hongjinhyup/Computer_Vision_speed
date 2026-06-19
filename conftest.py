"""pytest 가 src/ 레이아웃의 cvspeed 패키지를 import 할 수 있게 경로 추가."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
