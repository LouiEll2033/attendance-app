import streamlit as st
import cv2
import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av
import time

# ========== 설정 ==========
st.set_page_config(page_title='출석 체크 시스템', layout='wide')

RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
DB_PATH    = './face_db.pkl'

# ========== 얼굴 검출기 (OpenCV Haar Cascade) ==========
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces_haar(frame):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
    result = []
    for (x, y, w, h) in faces:
        result.append((x, y, x+w, y+h))
    return result

# ========== 얼굴 유사도 ==========
def is_same_face(face1, face2, threshold=0.80):
    f1 = cv2.resize(face1, (64,64))
    f2 = cv2.resize(face2, (64,64))
    hist1 = cv2.calcHist([f1], [0,1,2], None, [8,8,8], [0,256]*3)
    hist2 = cv2.calcHist([f2], [0,1,2], None, [8,8,8], [0,256]*3)
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL) > threshold

def find_matched_name(face_crop, db):
    for reg in db:
        if is_same_face(face_crop, reg['image']):
            return reg['name']
    return None

# ========== DB 저장/로드 ==========
def save_db(data):
    with open(DB_PATH, 'wb') as f:
        pickle.dump(data, f)

def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, 'rb') as f:
            return pickle.load(f)
    return []

# ========== 세션 상태 초기화 ==========
if 'registered_faces' not in st.session_state:
    st.session_state.registered_faces = load_db()
if 'attend_log' not in st.session_state:
    st.session_state.attend_log = []
if 'last_frame' not in st.session_state:
    st.session_state.last_frame = None
if 'last_face' not in st.session_state:
    st.session_state.last_face = None

# ========== 비디오 프로세서 ==========
class FaceProcessor(VideoProcessorBase):
    def __init__(self):
        self.db = st.session_state.registered_faces

    def recv(self, frame):
        img = frame.to_ndarray(format='bgr24')
        faces = detect_faces_haar(img)

        for (x1, y1, x2, y2) in faces:
            crop = img[y1:y2, x1:x2]
            name = find_matched_name(crop, self.db) if crop.size > 0 else None
            color = (0, 255, 0) if name else (0, 0, 255)
            cv2.rectangle(img, (x1,y1), (x2,y2), color, 3)
            label = name if name else '미등록'
            cv2.putText(img, label, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        st.session_state.last_frame = img.copy()
        if faces:
            x1,y1,x2,y2 = faces[0]
            st.session_state.last_face = img[y1:y2, x1:x2].copy()

        return av.VideoFrame.from_ndarray(img, format='bgr24')

# ========== UI ==========
st.title('📋 출석 체크 시스템')
tab1, tab2, tab3 = st.tabs(['📸 출석', '👤 얼굴 등록', '📋 출석 명단'])

# ===== 출석 탭 =====
with tab1:
    st.subheader('얼굴 인식 출석')
    ctx = webrtc_streamer(
        key='attend',
        video_processor_factory=FaceProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={'video': True, 'audio': False}
    )

    if st.button('✅ 출석 체크', use_container_width=True):
        face = st.session_state.last_face
        if face is not None and face.size > 0:
            name = find_matched_name(face, st.session_state.registered_faces)
            if name:
                already = any(r['이름'] == name for r in st.session_state.attend_log)
                if not already:
                    st.session_state.attend_log.append({
                        '번호'    : len(st.session_state.attend_log) + 1,
                        '이름'    : name,
                        '출석시각': datetime.now().strftime('%H:%M:%S')
                    })
                    st.success(f'✅ {name}님 출석 완료!')
                else:
                    st.warning(f'⚠️ {name}님은 이미 출석했습니다')
            else:
                st.error('❌ 미등록 얼굴입니다. 먼저 등록해주세요')
        else:
            st.error('❌ 얼굴이 감지되지 않았습니다')

    # 출석 명단 미리보기
    if st.session_state.attend_log:
        st.markdown('---')
        st.subheader(f'출석 현황: {len(st.session_state.attend_log)}명')
        df = pd.DataFrame(st.session_state.attend_log)
        st.dataframe(df, use_container_width=True)

        # CSV 다운로드
        csv = df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button('📥 출석부 다운로드 (CSV)',
                           data=csv.encode('utf-8-sig'),
                           file_name=f'attendance_{datetime.now().strftime("%Y%m%d")}.csv',
                           mime='text/csv',
                           use_container_width=True)

# ===== 얼굴 등록 탭 =====
with tab2:
    st.subheader('얼굴 등록')
    ctx2 = webrtc_streamer(
        key='register',
        video_processor_factory=FaceProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={'video': True, 'audio': False}
    )

    name_input = st.text_input('이름 입력')

    if st.button('📸 얼굴 등록', use_container_width=True):
        face = st.session_state.last_face
        if not name_input.strip():
            st.error('이름을 입력해주세요')
        elif face is None or face.size == 0:
            st.error('얼굴이 감지되지 않았습니다')
        else:
            matched = find_matched_name(face, st.session_state.registered_faces)
            if matched:
                st.warning(f'이미 등록된 얼굴입니다: {matched}')
            else:
                st.session_state.registered_faces.append({
                    'name' : name_input.strip(),
                    'image': face.copy()
                })
                save_db(st.session_state.registered_faces)
                st.success(f'✅ {name_input}님 등록 완료!')

    st.markdown('---')
    st.subheader(f'등록된 얼굴: {len(st.session_state.registered_faces)}명')
    for i, reg in enumerate(st.session_state.registered_faces):
        st.write(f'{i+1}. {reg["name"]}')

# ===== 출석 명단 탭 =====
with tab3:
    st.subheader('출석 명단')
    if st.session_state.attend_log:
        df = pd.DataFrame(st.session_state.attend_log)
        st.dataframe(df, use_container_width=True)
        csv = df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button('📥 CSV 다운로드',
                           data=csv.encode('utf-8-sig'),
                           file_name=f'attendance_{datetime.now().strftime("%Y%m%d")}.csv',
                           mime='text/csv',
                           use_container_width=True)
    else:
        st.info('아직 출석 기록이 없습니다')

    if st.button('🗑️ 출석 기록 리셋', use_container_width=True):
        st.session_state.attend_log = []
        st.rerun()
```

---

## ② GitHub에 올리기

**올려야 할 파일 2개**
```
cv/
 ├─ attendance_app.py
 └─ requirements.txt