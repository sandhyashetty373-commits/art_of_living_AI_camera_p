import time
import math
import base64
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
import folium
from streamlit_folium import st_folium

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Art of Living Agara - Safety Sentinel", layout="wide")
st.title("🛡️ Smart Tourist Safety & Emergency Alert Sentinel")
st.caption("Art of Living International Center, 21st KM Kanakapura Main Rd, Agara, Bengaluru (12.8253° N, 77.5083° E)")

# ---------------- LOAD AI MODELS ----------------
@st.cache_resource
def load_models():
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton keypoints
    obj_model = YOLO("yolov8n.pt")        # Person & bag tracking
    return pose_model, obj_model

pose_model, obj_model = load_models()

# ---------------- CAMPUS ZONES (AGARA) ----------------
AGARA_ZONES = {
    "Zone-01: Vishalakshi Mantap East Walkway": [12.8258, 77.5088],
    "Zone-02: Annapurna Dining Hall Exit": [12.8249, 77.5079],
    "Zone-03: Sumeru Mantap Trail": [12.8264, 77.5095],
    "Zone-04: Radha Kunj Garden Path": [12.8242, 77.5086],
}

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("⚙️ Agara Campus Sentinel Controls")
selected_zone = st.sidebar.selectbox("Select Active CCTV Zone", list(AGARA_ZONES.keys()))
crowd_limit = st.sidebar.slider("Crowd Surge Limit (Visitors)", 2, 15, 4)
fall_hold_sec = st.sidebar.slider("Fall Confirmation Timer (Sec)", 1, 5, 2)
enable_audio = st.sidebar.checkbox("🔊 Enable Siren Alarm on Alert", value=True)
staff_arrived = st.sidebar.checkbox("✅ Authorized Volunteer Arrived (Clear Alert)", value=False)

# ---------------- SESSION STATE ----------------
if "fall_start" not in st.session_state:
    st.session_state.fall_start = None
if "status" not in st.session_state:
    st.session_state.status = "NORMAL"
if "reason" not in st.session_state:
    st.session_state.reason = f"Monitoring {selected_zone}. All clear."
if "evidence" not in st.session_state:
    st.session_state.evidence = None

# ---------------- SIREN ALERT HELPER ----------------
def trigger_siren():
    siren_html = """
    <script>
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(750, ctx.currentTime);
      osc.frequency.linearRampToValueAtTime(1100, ctx.currentTime + 0.3);
      gain.gain.setValueAtTime(0.15, ctx.currentTime);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.45);
    </script>
    """
    st.components.v1.html(siren_html, height=0)

def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

# ---------------- DASHBOARD LAYOUT ----------------
col_cam, col_map = st.columns([1.3, 1])

with col_cam:
    st.subheader(f"📹 Live AI Feed — {selected_zone}")
    video_slot = st.empty()
    alert_slot = st.empty()

with col_map:
    st.subheader("🗺️ Agara Campus Dispatch Map")
    center_coords = [12.8253, 77.5083]
    zone_coords = AGARA_ZONES[selected_zone]

    m = folium.Map(location=center_coords, zoom_start=17)
    folium.Marker(
        center_coords,
        popup="Security Control Room (Agara Main Gate)",
        icon=folium.Icon(color="blue", icon="shield", prefix="fa"),
    ).add_to(m)

    pin_color = "red" if st.session_state.status != "NORMAL" else "green"
    folium.CircleMarker(
        location=zone_coords,
        radius=18,
        color=pin_color,
        fill=True,
        fill_color=pin_color,
        popup=f"{selected_zone} ({st.session_state.status})",
    ).add_to(m)

    st_folium(m, width=480, height=320, key="agara_map")

    st.subheader("📸 Incident Evidence Snapshot")
    snap_slot = st.empty()
    if st.session_state.evidence is not None:
        snap_slot.image(st.session_state.evidence, channels="BGR", caption="Captured on Emergency Trigger")
    else:
        snap_slot.info("Privacy Skeleton Mode: Faces are not saved unless an emergency triggers.")

# ---------------- LIVE WEBCAM LOOP ----------------
run_cam = st.toggle("▶️ Start Live Webcam Sentinel", value=False)

if run_cam:
    cap = cv2.VideoCapture(0)
    BAG_IDS = {24, 26, 28}  # Backpack, handbag, suitcase

    while cap.isOpened() and run_cam:
        ret, frame = cap.read()
        if not ret:
            st.error("Could not access laptop webcam.")
            break

        frame = cv2.resize(frame, (640, 480))
        view = frame.copy()

        pose_out = pose_model(frame, verbose=False)[0]
        obj_out = obj_model(frame, verbose=False)[0]

        fallen, standing, bags = [], [], []

        for box in obj_out.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if cls == 0:  # Person
                is_fallen = (x2 - x1) > ((y2 - y1) * 1.15)
                if is_fallen:
                    fallen.append((cx, cy))
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(view, "FALLEN VISITOR", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                else:
                    standing.append((cx, cy))
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(view, "Visitor", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            elif cls in BAG_IDS:  # Bag
                bags.append((cx, cy))
                cv2.rectangle(view, (x1, y1), (x2, y2), (255, 165, 0), 2)
                cv2.putText(view, "Visitor Bag", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

        # Draw Pose Keypoints
        if pose_out.keypoints is not None:
            for person_kp in pose_out.keypoints.xy:
                for kx, ky in person_kp:
                    if kx > 0 and ky > 0:
                        cv2.circle(view, (int(kx), int(ky)), 3, (255, 255, 0), -1)

        total_visitors = len(fallen) + len(standing)

        # ---------------- THREAT DECISION ENGINE ----------------
        if staff_arrived:
            st.session_state.fall_start = None
            st.session_state.status = "NORMAL"
            st.session_state.reason = f"✅ Incident cleared by verified volunteer at {selected_zone}."
        elif len(fallen) > 0:
            if st.session_state.fall_start is None:
                st.session_state.fall_start = time.time()
            elapsed = time.time() - st.session_state.fall_start

            if elapsed >= fall_hold_sec:
                st.session_state.status = "MEDICAL_FALL"
                st.session_state.reason = f"🚨 MEDICAL FALL at {selected_zone} ({int(elapsed)}s motionless). Dispatching medical volunteer!"
                if st.session_state.evidence is None:
                    st.session_state.evidence = frame.copy()

                # Fake-Helper Bag Theft Check
                for f_pt in fallen:
                    bystander_near = any(dist(f_pt, s_pt) < 160 for s_pt in standing)
                    bag_taken = any(
                        dist(f_pt, b_pt) > 130 and any(dist(s_pt, b_pt) < 110 for s_pt in standing)
                        for b_pt in bags
                    )
                    if bystander_near and bag_taken:
                        st.session_state.status = "CRITICAL_THEFT"
                        st.session_state.reason = (
                            f"⚠️ CRITICAL THEFT ESCALATION at {selected_zone}: "
                            "Bystander taking fallen visitor's bag! Locked until staff arrives."
                        )
                        st.session_state.evidence = frame.copy()
        elif total_visitors >= crowd_limit:
            st.session_state.status = "CROWD_SURGE"
            st.session_state.reason = f"🟠 CROWD SURGE at {selected_zone}: {total_visitors} visitors detected. Open side gate!"
        else:
            st.session_state.fall_start = None
            if st.session_state.status == "CROWD_SURGE":
                st.session_state.status = "NORMAL"
                st.session_state.reason = f"Monitoring {selected_zone}. All clear."

        cv2.putText(view, f"Visitors: {total_visitors}/{crowd_limit} | {st.session_state.status}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        video_slot.image(view, channels="BGR", use_container_width=True)

        if st.session_state.status in ("MEDICAL_FALL", "CRITICAL_THEFT"):
            alert_slot.error(st.session_state.reason)
            if enable_audio:
                trigger_siren()
        elif st.session_state.status == "CROWD_SURGE":
            alert_slot.warning(st.session_state.reason)
        else:
            alert_slot.success(st.session_state.reason)

        time.sleep(0.03)

    cap.release()
