"""Ahmed's Streamlit chat, interactive clarification, and request dashboard."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from marwan_pipeline import process_message

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "output" / "requests_dashboard.sqlite3"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Six useful fields are suggested per domain. They are NOT hard requirements:
# users can save and continue with fewer than six populated slots.
DOMAIN_SLOT_GUIDES = {
    "Transportation": [
        ("origin", "مكان الانطلاق"), ("destination", "الوجهة"),
        ("date", "تاريخ الرحلة"), ("time", "وقت الرحلة"),
        ("passengers", "عدد الركاب"), ("person", "اسم صاحب الحجز"),
    ],
    "Food": [
        ("product", "الوجبة أو المنتج"), ("quantity", "الكمية"),
        ("preference", "التفضيلات (مثل بدون بصل)"), ("date", "موعد الطلب"),
        ("time", "وقت التوصيل أو الاستلام"), ("location", "عنوان التوصيل"),
    ],
    "Shopping": [
        ("product", "المنتج"), ("quantity", "الكمية"),
        ("size", "المقاس"), ("color", "اللون"),
        ("price", "الميزانية أو السعر"), ("person", "اسم المستلم"),
    ],
    "Accommodation": [
        ("location", "مكان الإقامة"), ("date", "تاريخ الوصول"),
        ("duration", "مدة الإقامة"), ("guests", "عدد النزلاء"),
        ("room_number", "نوع أو رقم الغرفة"), ("price", "الميزانية"),
    ],
    "Healthcare": [
        ("service", "الخدمة الطبية"), ("specialty", "التخصص"),
        ("facility", "اسم المركز أو العيادة"), ("date", "التاريخ"),
        ("time", "الوقت"), ("person", "اسم المريض"),
    ],
    "Appointments": [
        ("service", "الخدمة أو الموعد"), ("facility", "المكان"),
        ("date", "التاريخ"), ("time", "الوقت"),
        ("person", "اسم صاحب الموعد"), ("location", "العنوان"),
    ],
}

def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            original_text TEXT NOT NULL,
            full_text TEXT NOT NULL,
            domain TEXT,
            intent TEXT,
            slots_json TEXT NOT NULL,
            missing_json TEXT NOT NULL,
            questions_json TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

def save_request(result, original_text, full_text, domain, request_id=None):
    now = datetime.now().isoformat(timespec="seconds")
    request_id = request_id or uuid.uuid4().hex[:10].upper()
    slots = result.get("slots", {})
    missing = result.get("missing_fields", [])
    questions = result.get("follow_up_questions", [])
    status = "مكتمل" if count_slots(slots) >= 6 else "يحتاج استكمال"
    with db() as conn:
        exists = conn.execute("SELECT id FROM requests WHERE id=?", (request_id,)).fetchone()
        if exists:
            conn.execute("""
                UPDATE requests SET updated_at=?, full_text=?, domain=?, intent=?,
                    slots_json=?, missing_json=?, questions_json=?, status=?, result_json=?
                WHERE id=?
            """, (now, full_text, domain, result.get("intent"),
                  json.dumps(slots, ensure_ascii=False),
                  json.dumps(missing, ensure_ascii=False),
                  json.dumps(questions, ensure_ascii=False), status,
                  json.dumps(result, ensure_ascii=False), request_id))
        else:
            conn.execute("""
                INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (request_id, now, now, original_text, full_text, domain,
                  result.get("intent"), json.dumps(slots, ensure_ascii=False),
                  json.dumps(missing, ensure_ascii=False),
                  json.dumps(questions, ensure_ascii=False), status,
                  json.dumps(result, ensure_ascii=False)))
        conn.commit()
    return request_id

def get_request(request_id):
    with db() as conn:
        row = conn.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
    return dict(row) if row else None

def list_requests():
    with db() as conn:
        rows = conn.execute("SELECT * FROM requests ORDER BY updated_at DESC").fetchall()
    return [dict(row) for row in rows]

def decode_json(value, fallback):
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback

def count_slots(slots):
    return sum(value not in (None, "", [], {}) for value in slots.values())

def clarification_prompts(domain, slots):
    guide = DOMAIN_SLOT_GUIDES.get(domain, [
        ("person", "الاسم"), ("service", "الخدمة المطلوبة"),
        ("date", "التاريخ"), ("time", "الوقت"),
        ("location", "المكان أو العنوان"), ("reference", "رقم الحجز أو الطلب"),
    ])
    missing = [(key, label) for key, label in guide if not slots.get(key)]
    return missing[:max(0, 6 - count_slots(slots))]

def render_request_result(result, domain, request_id):
    slots = result.get("slots", {})
    n_slots = count_slots(slots)
    guide = DOMAIN_SLOT_GUIDES.get(domain, [
        ("person", "الاسم"), ("service", "الخدمة المطلوبة"),
        ("date", "التاريخ"), ("time", "الوقت"),
        ("location", "المكان أو العنوان"), ("reference", "رقم الحجز أو الطلب"),
    ])

    st.subheader("نتيجة الطلب")
    c1, c2, c3 = st.columns(3)
    c1.metric("Intent", result.get("intent") or "غير محدد")
    c2.metric("Slots المكتملة", f"{n_slots} / 6")
    c3.metric("حالة الطلب", "مكتمل" if n_slots >= 6 else "يحتاج استكمال")

    st.markdown("**النص بعد التطبيع**")
    st.write(result.get("normalized_text", ""))
    left, right = st.columns(2)
    with left:
        st.markdown("**الكيانات المستخرجة (NER)**")
        entities = result.get("entities", [])
        if entities:
            st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
        else:
            st.info("لم يتم استخراج كيانات.")
    with right:
        st.markdown("**كل الـ Slots المطلوبة (6)**")
        slot_rows = []
        for key, label in guide:
            value = slots.get(key)
            slot_rows.append({
                "Slot": label,
                "القيمة": value if value not in (None, "", [], {}) else "لم يتم تحديدها",
                "الحالة": "مكتمل" if value not in (None, "", [], {}) else "ناقص",
            })
        st.dataframe(pd.DataFrame(slot_rows), use_container_width=True, hide_index=True)

    if n_slots < 6:
        missing = [(key, label) for key, label in guide
                   if slots.get(key) in (None, "", [], {})]
        st.markdown("---")
        st.subheader("استكمال كل المعلومات الناقصة")
        st.info(
            f"الموجود حاليًا {n_slots} من 6 Slots. املأ كل الخانات الناقصة في المرة دي، "
            "ثم اضغط حفظ الإجابات. لو فضلت معلومة ناقصة، هتظهر لك الخانة الناقصة مرة أخرى."
        )
        if missing:
            # One form submits all missing answers together; the next rerun displays
            # only fields that remain unfilled after the pipeline re-processes them.
            round_no = st.session_state.get(f"clarification_round_{request_id}", 0)
            with st.form(key=f"clarification_form_{request_id}_{round_no}"):
                answers = {}
                for slot_key, slot_label in missing:
                    answers[slot_key] = st.text_input(
                        f"اكتب {slot_label}",
                        key=f"clarification_{request_id}_{round_no}_{slot_key}",
                        placeholder=f"اكتب {slot_label} هنا...",
                    )
                submitted = st.form_submit_button(
                    "حفظ كل الإجابات وتحديث الـ Slots",
                    type="primary",
                    use_container_width=True,
                )
            if submitted:
                provided = [
                    f"{label}: {answers[key].strip()}"
                    for key, label in missing if answers.get(key, "").strip()
                ]
                if not provided:
                    st.warning("اكتب إجابة واحدة على الأقل قبل المتابعة.")
                else:
                    active = get_request(request_id)
                    combined = active["full_text"] + " . " + " . ".join(provided)
                    try:
                        with st.spinner("جاري تحديث الطلب وإعادة استخراج الـ Slots..."):
                            updated = process_message(
                                combined,
                                domain=active["domain"],
                                reference_date=date.today().isoformat(),
                            )
                        save_request(updated, active["original_text"], combined,
                                     active["domain"], request_id)
                        st.session_state["active_request_id"] = request_id
                        st.session_state[f"clarification_round_{request_id}"] = round_no + 1
                        st.success("تم حفظ الإجابات وتحديث الطلب. راجع الخانات التي ما زالت ناقصة.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"تعذر تحديث الطلب: {exc}")
                        st.caption("الطلب السابق ما زال محفوظًا ويمكنك إعادة المحاولة.")
    else:
        st.success("اكتملت جميع الـ 6 Slots. تم تحديث حالة الطلب إلى مكتمل.")

    if result.get("missing_fields"):
        st.caption("ملاحظات الموديل حول الحقول الأساسية:")
        for field in result["missing_fields"]:
            st.write(f"- {field}")
    if result.get("unresolved_values"):
        st.warning("قيم تحتاج توضيحًا")
        st.json(result["unresolved_values"])
    if result.get("conflicts"):
        st.warning("تعارضات في الطلب")
        st.json(result["conflicts"])
    with st.expander("عرض JSON الكامل"):
        st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")

st.set_page_config(page_title="Egyptian Dialect Assistant", page_icon="💬", layout="wide")
st.title("Egyptian Dialect to Structured Data")
st.caption("محادثة تفاعلية لتحويل الطلبات باللهجة المصرية إلى بيانات منظمة، مع متابعة الطلبات.")

with st.sidebar:
    st.header("إعدادات الطلب")
    domain_choice = st.selectbox(
        "مجال الطلب (Domain)",
        ["غير محدد", "Transportation", "Food", "Shopping", "Accommodation", "Healthcare", "Appointments"],
    )
    reference_date = st.date_input("التاريخ المرجعي", value=date.today())
    st.caption("يمكن حفظ الطلب حتى لو كان يحتوي على أقل من 6 Slots. الأسئلة التوضيحية لا تمنعك من المتابعة.")

tab_chat, tab_dashboard = st.tabs(["💬 محادثة واستكمال الطلب", "📊 لوحة إدارة الطلبات"])

with tab_chat:
    st.subheader("ابدأ طلبًا جديدًا أو أكمل طلبًا سابقًا")
    saved = list_requests()
    # Keep the currently active request selected across Streamlit reruns.
    # Include it even after completion so the final Slots table remains visible.
    active_id = st.session_state.get("active_request_id")
    selectable = [r for r in saved if r["status"] != "مكتمل" or r["id"] == active_id]
    choices = {"طلب جديد": None}
    labels_by_id = {}
    for row in selectable:
        label = f'{row["id"]} | {row["intent"] or "غير محدد"} | {row["original_text"][:45]}'
        choices[label] = row["id"]
        labels_by_id[row["id"]] = label
    desired_id = st.session_state.get("active_request_id")
    desired_label = labels_by_id.get(desired_id, "طلب جديد")
    current_label = st.session_state.get("pending_request_selector")
    if current_label not in choices or (desired_id and current_label == "طلب جديد"):
        st.session_state["pending_request_selector"] = desired_label
    selected_label = st.selectbox("استكمال طلب محفوظ", list(choices.keys()), key="pending_request_selector")
    selected_id = choices[selected_label]
    if not selectable:
        st.info("لا توجد طلبات معلقة حاليًا. اكتب طلبًا جديدًا.")

    if selected_id:
        active = get_request(selected_id)
        st.info(f'الطلب الأصلي: {active["original_text"]}')
        current_result = decode_json(active["result_json"], {})
        render_request_result(current_result, active["domain"], selected_id)
    else:
        new_text = st.text_area(
            "اكتب طلبك باللهجة المصرية",
            placeholder="مثال: عايز احجز تذكرة من القاهرة لإسكندرية بكرة الساعة 7 الصبح لشخصين",
            height=130,
            key="new_request_text",
        )
        if st.button("حلّل واحفظ الطلب", type="primary", use_container_width=True):
            if not new_text.strip():
                st.warning("اكتب رسالة الأول.")
            else:
                chosen_domain = None if domain_choice == "غير محدد" else domain_choice
                try:
                    with st.spinner("جاري تحليل الرسالة..."):
                        result = process_message(
                            new_text.strip(), domain=chosen_domain,
                            reference_date=reference_date.isoformat(),
                        )
                    request_id = save_request(result, new_text.strip(), new_text.strip(), chosen_domain)
                    st.session_state["active_result"] = result
                    st.session_state["active_request_id"] = request_id
                    st.success(f"تم حفظ الطلب برقم {request_id}. يمكنك استكماله أو الانتقال لطلب آخر.")
                    render_request_result(result, chosen_domain, request_id)
                except Exception as exc:
                    st.error(f"تعذر تحليل الطلب: {exc}")
                    st.info("لم يتم إنشاء سجل ناقص. تأكد من ملفات الموديلات والمكتبات ثم أعد المحاولة.")

with tab_dashboard:
    st.subheader("لوحة إدارة الطلبات")
    rows = list_requests()
    if not rows:
        st.info("لا توجد طلبات محفوظة حتى الآن. ابدأ بإدخال طلب من تبويب المحادثة.")
    else:
        frame = pd.DataFrame([{
            "رقم الطلب": r["id"],
            "تاريخ الإنشاء": r["created_at"],
            "آخر تحديث": r["updated_at"],
            "المجال": r["domain"] or "غير محدد",
            "Intent": r["intent"] or "غير محدد",
            "عدد Slots": f"{count_slots(decode_json(r['slots_json'], {}))}/6",
            "الحالة": r["status"],
            "الطلب": r["original_text"],
        } for r in rows])
        total = len(rows)
        complete = sum(r["status"] == "مكتمل" for r in rows)
        a, b, c = st.columns(3)
        a.metric("إجمالي الطلبات", total)
        b.metric("طلبات مكتملة", complete)
        c.metric("تحتاج استكمال", total - complete)

        filter_status = st.selectbox("تصفية حسب الحالة", ["الكل", "مكتمل", "يحتاج استكمال"])
        shown = frame if filter_status == "الكل" else frame[frame["الحالة"] == filter_status]
        st.dataframe(shown, use_container_width=True, hide_index=True)
        st.download_button(
            "تصدير الطلبات CSV",
            data=shown.to_csv(index=False).encode("utf-8-sig"),
            file_name="requests_dashboard.csv",
            mime="text/csv",
        )
        selected_request = st.selectbox("عرض تفاصيل طلب", [r["id"] for r in rows])
        detail = get_request(selected_request)
        if detail:
            st.markdown(f'**الطلب:** {detail["original_text"]}')
            st.markdown(f'**الحالة:** {detail["status"]} · **Intent:** {detail["intent"] or "غير محدد"}')
            st.markdown("**Slots:**")
            st.json(decode_json(detail["slots_json"], {}))
            st.markdown("**الأسئلة / الحقول الناقصة:**")
            missing = decode_json(detail["missing_json"], [])
            questions = decode_json(detail["questions_json"], [])
            if missing or questions:
                for item in missing:
                    st.write(f"- {item}")
                for item in questions:
                    st.caption(item)
            else:
                st.success("لا توجد حقول أساسية ناقصة.")
