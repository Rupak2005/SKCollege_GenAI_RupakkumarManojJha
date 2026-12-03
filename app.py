import re
import unicodedata
import fitz
import streamlit as st
from ingest import process_pdfs
from rag_chain import get_answer, generate_policy_brief

SUPPORTED_LANGUAGES = [
    "English",
    "Hinglish",
    "Hindi",
    "Marathi",
    "Gujarati",
    "Tamil",
    "Telugu",
    "Bengali",
    "Kannada",
    "Malayalam",
    "Punjabi",
    "Spanish",
]

MODE_CHOICES = [
    "Detailed Policy Explanation",
    "Exclusions & Waiting Periods",
    "Claim & Eligibility Guide",
    "Quick 2-Line Summary",
]

MODE_SHORT_LABELS = {
    "Detailed Policy Explanation": "📖 Detailed",
    "Exclusions & Waiting Periods": "⏳ Exclusions & Wait",
    "Claim & Eligibility Guide": "📝 Claim Guide",
    "Quick 2-Line Summary": "⚡ Quick Summary",
}

MODE_DESCRIPTIONS = {
    "Detailed Policy Explanation": "Structured breakdown with headings & bullet points.",
    "Exclusions & Waiting Periods": "Focuses on exclusions, waiting periods, sub-limits & co-pay.",
    "Claim & Eligibility Guide": "Focuses on eligibility, documents, steps & timelines.",
    "Quick 2-Line Summary": "Short, direct answer in 2-3 sentences.",
}

MODE_AUTO_PROMPTS = {
    "Detailed Policy Explanation": "Give a clear overview of coverage benefits and key terms in this policy.",
    "Exclusions & Waiting Periods": "What are the waiting periods, exclusions, sub-limits, and co-payment rules?",
    "Claim & Eligibility Guide": "What is the claim process, eligibility criteria, timelines, and required documents?",
    "Quick 2-Line Summary": "Summarize the most important coverage and claim rule of this policy in 2-3 lines.",
}

INSURANCE_SCENARIOS = {
    "Pre-Existing Disease (PED)": "Check coverage rules, waiting period, and conditions for Pre-Existing Diseases in this policy.",
    "Hospitalization & Room Rent": "Check inpatient hospitalization coverage, room rent cap, ICU limit, and proportionate deduction rules.",
    "Non-Covered & Exclusions": "Check all excluded treatments, non-payable items, and general exclusions in this policy.",
    "Claim Settlement & Documents": "Check cashless vs reimbursement claim steps, intimation deadline, and required claim documents.",
}

RED_FLAG_SITUATIONS = {
    "Emergency Admission": "Check emergency hospitalization rules, network vs non-network hospital conditions, and intimation timelines in this policy.",
    "Planned Surgery": "Check planned surgery pre-authorization, waiting periods, sub-limits, and co-payment conditions in this policy.",
    "Pre-Existing Condition": "Check waiting period, disclosure rules, and coverage restrictions for pre-existing conditions in this policy.",
    "Higher Room Category": "Check room rent limits, proportionate deduction clauses, and ICU charges if a higher room category is chosen.",
}

CLAUSE_RADAR_TAGS = [
    ("⏳ Waiting Period", "Extract all waiting period rules (initial, specific illness, PED) from this policy."),
    ("🚫 Exclusions", "List major exclusions and non-covered items mentioned in this policy."),
    ("🏥 Room Rent", "Explain room rent limits, ICU caps, and proportionate deductions in this policy."),
    ("📝 Claim Rules", "Summarize cashless and reimbursement claim steps, timelines, and required documents."),
    ("💳 Co-Pay & Limits", "Identify any co-payment, deductible, or disease-wise sub-limits in this policy."),
]

st.set_page_config(
    page_title="InsureEase AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

UI_TEXT = {
    "English": {
        "hero_title": "🩺 InsureEase AI — Health Insurance Policy Dashboard",
        "hero_sub": "Groq AI + LangChain + FAISS • Multi-page health policy intelligence, clause Q&A & page verification",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 Policy Q&A Chat",
        "view_brief": "📋 Policy Summary & Checklist",
        "view_explorer": "🔎 Page Clause Explorer",
        "upload_header": "📄 Upload Policy PDF(s)",
        "analyze_btn": "⚡ Analyze Policy",
        "controls_header": "⚙️ Assistant Controls",
        "lang_label": "🌐 App & Output Language",
        "mode_label": "🎛️ Clickable Response Mode Boxes",
        "topk_label": "📑 Retrieved Context Chunks",
        "clear_btn": "🗑️ Clear Chat",
        "kpi_policies": "Policies Loaded",
        "kpi_policies_hint": "Uploaded files & brief",
        "kpi_pages": "Pages Indexed",
        "kpi_pages_hint": "Page jump & stats",
        "kpi_chunks": "Vector Chunks",
        "kpi_chunks_hint": "Tune retrieval Top-K",
        "kpi_mode": "Active Mode",
        "kpi_mode_hint": "Current answer style",
        "quick_title": "⚡ Quick Policy Prompts",
        "quick_sub": "Click any preset below to ask and jump straight to the answer.",
        "q1_btn": "⏳ Waiting Periods",
        "q1_prompt": "What are the waiting periods mentioned in this policy?",
        "q2_btn": "🚫 Exclusions",
        "q2_prompt": "What major exclusions or non-covered items are listed?",
        "q3_btn": "🏥 Room Rent / Limits",
        "q3_prompt": "Are there any room rent limits, sub-limits, or co-payment rules?",
        "q4_btn": "📝 Claim Process",
        "q4_prompt": "What is the claim process and what documents are required?",
        "chat_placeholder": "Ask anything about coverage, exclusions, waiting periods, or claims...",
        "sources_label": "📌 Source Clause & Page References",
        "brief_title": "📋 Automated Policy Brief & Verification Checklist",
        "brief_sub": "Generate a structured summary of coverage, waiting periods, exclusions, and claim checks from your policy PDF.",
        "brief_empty_title": "No Policy Analyzed Yet",
        "brief_empty_sub": "Upload a policy PDF in the sidebar and click Analyze Policy to generate a structured brief.",
        "brief_btn": "✨ Generate / Refresh Policy Brief",
        "brief_hint": "Click Generate / Refresh Policy Brief to extract an overview, exclusions, and claim checklist from your policy.",
        "exp_title": "🔎 Page-by-Page Policy Text & Keyword Search",
        "exp_sub": "Filter matching lines by keyword or expand a page only when needed.",
        "exp_empty_title": "No Policy Pages Available",
        "exp_empty_sub": "Upload a policy PDF in the sidebar and click Analyze Policy to inspect pages.",
        "exp_file_lbl": "Select Policy File",
        "exp_page_lbl": "Select Page Number",
        "exp_kw_lbl": "Filter/Highlight Keyword (optional)",
        "exp_kw_ph": "e.g., exclusion, claim, maternity",
        "export_btn": "📥 Download Report (PDF)",
        "box_options_title": "🎛️ Dialogue Box Controls",
        "history_title": "🕒 Saved Session & Q&A History",
        "history_empty": "No Q&A history saved yet. Ask a question or run a check to save history here.",
    },
    "Hinglish": {
        "hero_title": "🩺 InsureEase AI — Health Insurance Policy Dashboard",
        "hero_sub": "Groq AI + LangChain + FAISS • Multi-page health policy dashboard, Q&A aur page verification",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 Policy Q&A Chat",
        "view_brief": "📋 Policy Summary & Checklist",
        "view_explorer": "🔎 Page Clause Explorer",
        "upload_header": "📄 Policy PDF Upload Karein",
        "analyze_btn": "⚡ Analyze Policy",
        "controls_header": "⚙️ Assistant Controls",
        "lang_label": "🌐 App & Output Language",
        "mode_label": "🎛️ Clickable Response Mode Boxes",
        "topk_label": "📑 Retrieved Context Chunks",
        "clear_btn": "🗑️ Clear Chat",
        "kpi_policies": "Policies Loaded",
        "kpi_policies_hint": "Files & brief shortcut",
        "kpi_pages": "Pages Indexed",
        "kpi_pages_hint": "Page explorer & count",
        "kpi_chunks": "Vector Chunks",
        "kpi_chunks_hint": "Top-K chunks set karein",
        "kpi_mode": "Active Mode",
        "kpi_mode_hint": "Current answer style",
        "quick_title": "⚡ Quick Policy Prompts",
        "quick_sub": "Kisi bhi option par click karke turant answer dekhein.",
        "q1_btn": "⏳ Waiting Periods",
        "q1_prompt": "Is policy mein waiting period kya diya gaya hai?",
        "q2_btn": "🚫 Exclusions",
        "q2_prompt": "Is policy mein kaunse major exclusions ya non-covered cheezein hain?",
        "q3_btn": "🏥 Room Rent / Limits",
        "q3_prompt": "Kya room rent limit, sub-limit ya co-payment ke rules hain?",
        "q4_btn": "📝 Claim Process",
        "q4_prompt": "Claim process kya hai aur kaunse documents chahiye?",
        "chat_placeholder": "Coverage, exclusions, waiting period ya claim ke baare mein poochein...",
        "sources_label": "📌 Source Clause & Page References",
        "brief_title": "📋 Automated Policy Brief & Verification Checklist",
        "brief_sub": "Apni policy PDF se coverage, waiting period, exclusions aur claim checklist banayein.",
        "brief_empty_title": "Abhi Koi Policy Analyze Nahi Hui",
        "brief_empty_sub": "Sidebar se PDF upload karke Analyze Policy par click karein.",
        "brief_btn": "✨ Generate / Refresh Policy Brief",
        "brief_hint": "Policy brief aur checklist dekhne ke liye Generate / Refresh Policy Brief dabayein.",
        "exp_title": "🔎 Page-by-Page Policy Text & Keyword Search",
        "exp_sub": "Keyword se matching lines dekhein ya zaroorat padne par page expand karein.",
        "exp_empty_title": "Koi Policy Pages Available Nahi Hain",
        "exp_empty_sub": "Pages dekhne ke liye sidebar se PDF upload karke Analyze Policy dabayein.",
        "exp_file_lbl": "Policy File Chunein",
        "exp_page_lbl": "Page Number Chunein",
        "exp_kw_lbl": "Keyword Filter (optional)",
        "exp_kw_ph": "jaise: exclusion, claim, maternity",
        "export_btn": "📥 Report Download Karein (PDF)",
        "box_options_title": "🎛️ Dialogue Box Controls",
        "history_title": "🕒 Saved Session & Q&A History",
        "history_empty": "Abhi koi history save nahi hui hai. Koi sawal poochein ya check chalayein.",
    },
    "Hindi": {
        "hero_title": "🩺 InsureEase AI — हेल्थ इंश्योरेंस पॉलिसी डैशबोर्ड",
        "hero_sub": "Groq AI + LangChain + FAISS • हेल्थ पॉलिसी डैशबोर्ड, प्रश्नोत्तर और पेज सत्यापन",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 पॉलिसी प्रश्नोत्तर (Q&A)",
        "view_brief": "📋 पॉलिसी सारांश और चेकलिस्ट",
        "view_explorer": "🔎 पेज क्लॉज़ एक्सप्लोरर",
        "upload_header": "📄 पॉलिसी PDF अपलोड करें",
        "analyze_btn": "⚡ पॉलिसी का विश्लेषण करें",
        "controls_header": "⚙️ असिस्टेंट नियंत्रण",
        "lang_label": "🌐 ऐप और उत्तर भाषा",
        "mode_label": "🎛️ क्लिक करने योग्य रिस्पॉन्स मोड बॉक्स",
        "topk_label": "📑 संदर्भ खंड (Top-K Chunks)",
        "clear_btn": "🗑️ चैट साफ़ करें",
        "kpi_policies": "लोड की गई पॉलिसियाँ",
        "kpi_policies_hint": "फ़ाइल और सारांश",
        "kpi_pages": "इंडेक्स किए गए पेज",
        "kpi_pages_hint": "पेज देखें",
        "kpi_chunks": "वेक्टर चंक्स",
        "kpi_chunks_hint": "Top-K बदलें",
        "kpi_mode": "सक्रिय मोड",
        "kpi_mode_hint": "वर्तमान उत्तर शैली",
        "quick_title": "⚡ त्वरित पॉलिसी प्रश्न",
        "quick_sub": "तुरंत उत्तर पाने के लिए किसी भी विकल्प पर क्लिक करें।",
        "q1_btn": "⏳ प्रतीक्षा अवधि (Waiting)",
        "q1_prompt": "इस पॉलिसी में प्रतीक्षा अवधि (waiting period) के क्या नियम हैं?",
        "q2_btn": "🚫 अपवाद (Exclusions)",
        "q2_prompt": "इस पॉलिसी में कौन-से प्रमुख अपवाद या गैर-कवर मदें दी गई हैं?",
        "q3_btn": "🏥 रूम रेंट / सीमाएँ",
        "q3_prompt": "क्या रूम रेंट सीमा, सब-लिमिट या को-पेमेंट के नियम हैं?",
        "q4_btn": "📝 क्लेम प्रक्रिया",
        "q4_prompt": "क्लेम प्रक्रिया क्या है और कौन-से दस्तावेज़ आवश्यक हैं?",
        "chat_placeholder": "कवरेज, अपवाद, प्रतीक्षा अवधि या क्लेम के बारे में पूछें...",
        "sources_label": "📌 स्रोत नियम और पृष्ठ संदर्भ",
        "brief_title": "📋 स्वचालित पॉलिसी संक्षेप और सत्यापन चेकलिस्ट",
        "brief_sub": "अपनी पॉलिसी PDF से कवरेज, प्रतीक्षा अवधि, अपवाद और क्लेम चेकलिस्ट तैयार करें।",
        "brief_empty_title": "अभी कोई पॉलिसी विश्लेषित नहीं है",
        "brief_empty_sub": "साइडबार से PDF अपलोड करें और पॉलिसी का विश्लेषण करें पर क्लिक करें।",
        "brief_btn": "✨ पॉलिसी संक्षेप बनाएँ / रीफ़्रेश करें",
        "brief_hint": "पॉलिसी संक्षेप और चेकलिस्ट देखने के लिए बटन दबाएँ।",
        "exp_title": "🔎 पृष्ठ-दर-पृष्ठ पॉलिसी पाठ और शब्द खोज",
        "exp_sub": "कीवर्ड से पंक्तियाँ फ़िल्टर करें या ज़रूरत पड़ने पर पृष्ठ खोलें।",
        "exp_empty_title": "कोई पॉलिसी पृष्ठ उपलब्ध नहीं है",
        "exp_empty_sub": "पृष्ठ देखने के लिए साइडबार से PDF अपलोड करें और विश्लेषण करें।",
        "exp_file_lbl": "पॉलिसी फ़ाइल चुनें",
        "exp_page_lbl": "पृष्ठ संख्या चुनें",
        "exp_kw_lbl": "कीवर्ड फ़िल्टर (वैकल्पिक)",
        "exp_kw_ph": "जैसे: exclusion, claim, maternity",
        "export_btn": "📥 रिपोर्ट डाउनलोड करें (PDF)",
        "box_options_title": "🎛️ डायलॉग बॉक्स नियंत्रण",
        "history_title": "🕒 सहेजा गया सत्र और प्रश्नोत्तर इतिहास",
        "history_empty": "अभी कोई इतिहास सहेजा नहीं गया है। प्रश्न पूछें या जाँच करें।",
    },
    "Marathi": {
        "hero_title": "🩺 InsureEase AI — हेल्थ इन्शुरन्स पॉलिसी डॅशबोर्ड",
        "hero_sub": "Groq AI + LangChain + FAISS • हेल्थ पॉलिसी प्रश्नोत्तरे, सारांश आणि पान पडताळणी",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 पॉलिसी प्रश्नोत्तरे (Q&A)",
        "view_brief": "📋 पॉलिसी सारांश आणि चेकलिस्ट",
        "view_explorer": "🔎 पान क्लॉज एक्सप्लोरर",
        "upload_header": "📄 पॉलिसी PDF अपलोड करा",
        "analyze_btn": "⚡ पॉलिसीचे विश्लेषण करा",
        "controls_header": "⚙️ असिस्टंट नियंत्रणे",
        "lang_label": "🌐 अ‍ॅप आणि उत्तराची भाषा",
        "mode_label": "🎛️ क्लिक करण्यायोग्य रिस्पॉन्स मोड बॉक्स",
        "topk_label": "📑 संदर्भ विभाग (Top-K Chunks)",
        "clear_btn": "🗑️ चॅट साफ करा",
        "kpi_policies": "लोड केलेल्या पॉलिसी",
        "kpi_policies_hint": "फायली व पर्याय",
        "kpi_pages": "इंडेक्स केलेली पाने",
        "kpi_pages_hint": "पाने पहा",
        "kpi_chunks": "वेक्टर चंक्स",
        "kpi_chunks_hint": "Top-K बदला",
        "kpi_mode": "सक्रिय मोड",
        "kpi_mode_hint": "सध्याची उत्तर शैली",
        "quick_title": "⚡ जलद पॉलिसी प्रश्न",
        "quick_sub": "पॉलिसीबद्दल प्रश्न त्वरित विचारण्यासाठी कोणत्याही पर्यायावर क्लिक करा.",
        "q1_btn": "⏳ प्रतीक्षा कालावधी",
        "q1_prompt": "या पॉलिसीमध्ये प्रतीक्षा कालावधी (waiting period) चे नियम काय आहेत?",
        "q2_btn": "🚫 वगळलेले घटक",
        "q2_prompt": "या पॉलिसीमध्ये कोणते प्रमुख अपवाद किंवा कव्हर नसलेले घटक आहेत?",
        "q3_btn": "🏥 रूम रेंट / मर्यादा",
        "q3_prompt": "रूम रेंट मर्यादा, सब-लिमिट किंवा को-पेमेंट नियम आहेत का?",
        "q4_btn": "📝 क्लेम प्रक्रिया",
        "q4_prompt": "क्लेम प्रक्रिया काय आहे आणि कोणती कागदपत्रे लागतात?",
        "chat_placeholder": "कव्हरेज, अपवाद, प्रतीक्षा कालावधी किंवा क्लेमबद्दल विचारा...",
        "sources_label": "📌 संदर्भ कलम आणि पान तपशील",
        "brief_title": "📋 स्वयंचलित पॉलिसी सारांश आणि चेकलिस्ट",
        "brief_sub": "पॉलिसी PDF मधून कव्हरेज, प्रतीक्षा कालावधी, अपवाद आणि क्लेम चेकलिस्ट तयार करा.",
        "brief_empty_title": "अद्याप कोणतीही पॉलिसी तपासलेली नाही",
        "brief_empty_sub": "साइडबारमधून PDF अपलोड करा आणि पॉलिसीचे विश्लेषण करा क्लिक करा.",
        "brief_btn": "✨ पॉलिसी सारांश तयार / रिफ्रेश करा",
        "brief_hint": "सारांश आणि चेकलिस्ट पाहण्यासाठी बटणावर क्लिक करा.",
        "exp_title": "🔎 पाननिहाय पॉलिसी मजकूर आणि शब्द शोध",
        "exp_sub": "कीवर्डनुसार ओळी फिल्टर करा किंवा गरज असल्यास पान उघडा.",
        "exp_empty_title": "कोणतीही पॉलिसी पाने उपलब्ध नाहीत",
        "exp_empty_sub": "पाने पाहण्यासाठी साइडबारमधून PDF अपलोड करा आणि विश्लेषण करा.",
        "exp_file_lbl": "पॉलिसी फाइल निवडा",
        "exp_page_lbl": "पान क्रमांक निवडा",
        "exp_kw_lbl": "कीवर्ड फिल्टर (ऐच्छिक)",
        "exp_kw_ph": "उदा. exclusion, claim, maternity",
        "export_btn": "📥 अहवाल डाउनलोड करा (PDF)",
        "box_options_title": "🎛️ डायलॉग बॉक्स पर्याय",
        "history_title": "🕒 जतन केलेला सत्र व प्रश्नोत्तर इतिहास",
        "history_empty": "अद्याप कोणताही इतिहास जतन केलेला नाही.",
    },
    "Gujarati": {
        "hero_title": "🩺 InsureEase AI — હેલ્થ ઇન્સ્યોરન્સ પોલિસી ડેશબોર્ડ",
        "hero_sub": "Groq AI + LangChain + FAISS • હેલ્થ પોલિસી પ્રશ્નોત્તરી, સારાંશ અને પેજ ચકાસણી",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 પોલિસી પ્રશ્નોત્તરી (Q&A)",
        "view_brief": "📋 પોલિસી સારાંશ અને ચેકલિસ્ટ",
        "view_explorer": "🔎 પેજ કલમ એક્સપ્લોરર",
        "upload_header": "📄 પોલિસી PDF અપલોડ કરો",
        "analyze_btn": "⚡ પોલિસીનું વિશ્લેષણ કરો",
        "controls_header": "⚙️ આસિસ્ટન્ટ નિયંત્રણો",
        "lang_label": "🌐 એપ અને જવાબની ભાષા",
        "mode_label": "🎛️ ક્લિક કરી શકાય તેવા રિસ્પોન્સ મોડ બોક્સ",
        "topk_label": "📑 સંદર્ભ વિભાગો (Top-K Chunks)",
        "clear_btn": "🗑️ ચેટ સાફ કરો",
        "kpi_policies": "લોડ કરેલી પોલિસીઓ",
        "kpi_policies_hint": "ફાઈલ અને વિકલ્પો",
        "kpi_pages": "ઇન્ડેક્સ થયેલાં પાનાં",
        "kpi_pages_hint": "પાનાં જુઓ",
        "kpi_chunks": "વેક્ટર ચંક્સ",
        "kpi_chunks_hint": "Top-K બદલો",
        "kpi_mode": "સક્રિય મોડ",
        "kpi_mode_hint": "વર્તમાન જવાબ શૈલી",
        "quick_title": "⚡ ઝડપી પોલિસી પ્રશ્નો",
        "quick_sub": "સામાન્ય પ્રશ્નો તરત પૂછવા માટે કોઈપણ વિકલ્પ પર ક્લિક કરો.",
        "q1_btn": "⏳ પ્રતીક્ષા સમયગાળો",
        "q1_prompt": "આ પોલિસીમાં પ્રતીક્ષા સમયગાળા (waiting period) ના શું નિયમો છે?",
        "q2_btn": "🚫 બાકાત રાખેલ બાબતો",
        "q2_prompt": "આ પોલિસીમાં કઈ મુખ્ય બાબતો કવર થતી નથી (exclusions)?",
        "q3_btn": "🏥 રૂમ રેન્ટ / મર્યાદાઓ",
        "q3_prompt": "શું રૂમ રેન્ટ મર્યાદા, સબ-લિમિટ અથવા કો-પેમેન્ટ નિયમો છે?",
        "q4_btn": "📝 ક્લેમ પ્રક્રિયા",
        "q4_prompt": "ક્લેમ પ્રક્રિયા શું છે અને કયા દસ્તાવેજો જરૂરી છે?",
        "chat_placeholder": "કવરેજ, બાકાત બાબતો, પ્રતીક્ષા સમયગાળો અથવા ક્લેમ વિશે પૂછો...",
        "sources_label": "📌 સ્રોત કલમ અને પાનાં સંદર્ભ",
        "brief_title": "📋 સ્વચાલિત પોલિસી સારાંશ અને ચેકલિસ્ટ",
        "brief_sub": "પોલિસી PDF માંથી કવરેજ, પ્રતીક્ષા સમયગાળો, બાકાત બાબતો અને ક્લેમ ચેકલિસ્ટ બનાવો.",
        "brief_empty_title": "હજી કોઈ પોલિસીનું વિશ્લેષણ થયું નથી",
        "brief_empty_sub": "સાઇડબારમાંથી PDF અપલોડ કરો અને પોલિસીનું વિશ્લેષણ કરો પર ક્લિક કરો.",
        "brief_btn": "✨ પોલિસી સારાંશ બનાવો / રિફ્રેશ કરો",
        "brief_hint": "સારાંશ અને ચેકલિસ્ટ જોવા માટે બટન દબાવો.",
        "exp_title": "🔎 પાનાવાર પોલિસી લખાણ અને શબ્દ શોધ",
        "exp_sub": "કીવર્ડથી લીટીઓ ફિલ્ટર કરો અથવા જરૂર પડે ત્યારે પાનું ખોલો.",
        "exp_empty_title": "કોઈ પોલિસી પાનાં ઉપલબ્ધ નથી",
        "exp_empty_sub": "પાનાં જોવા માટે સાઇડબારમાંથી PDF અપલોડ કરી વિશ્લેષણ કરો.",
        "exp_file_lbl": "પોલિસી ફાઈલ પસંદ કરો",
        "exp_page_lbl": "પાના નંબર પસંદ કરો",
        "exp_kw_lbl": "કીવર્ડ ફિલ્ટર (વૈકલ્પિક)",
        "exp_kw_ph": "જેમ કે: exclusion, claim, maternity",
        "export_btn": "📥 રિપોર્ટ ડાઉનલોડ કરો (PDF)",
        "box_options_title": "🎛️ ડાયલોગ બોક્સ વિકલ્પો",
        "history_title": "🕒 સાચવેલ સત્ર અને પ્રશ્નોત્તરી ઇતિહાસ",
        "history_empty": "હજી કોઈ ઇતિહાસ સાચવ્યો નથી.",
    },
    "Tamil": {
        "hero_title": "🩺 InsureEase AI — ஹெல்த் இன்சூரன்ஸ் பாலிசி டாஷ்போர்டு",
        "hero_sub": "Groq AI + LangChain + FAISS • ஹெல்த் பாலிசி கேள்வி-பதில், சுருக்கம் & பக்க சரிபார்ப்பு",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 பாலிசி கேள்வி-பதில்",
        "view_brief": "📋 பாலிசி சுருக்கம் & சரிபார்ப்புப் பட்டியல்",
        "view_explorer": "🔎 பக்க விதி ஆய்வு",
        "upload_header": "📄 பாலிசி PDF பதிவேற்றவும்",
        "analyze_btn": "⚡ பாலிசியை ஆய்வு செய்",
        "controls_header": "⚙️ உதவியாளர் கட்டுப்பாடுகள்",
        "lang_label": "🌐 ஆப் & பதில் மொழி",
        "mode_label": "🎛️ கிளிக் செய்யக்கூடிய பதில் முறை பெட்டிகள்",
        "topk_label": "📑 சூழல் பிரிவுகள் (Top-K Chunks)",
        "clear_btn": "🗑️ அரட்டையை அழி",
        "kpi_policies": "ஏற்றப்பட்ட பாலிசிகள்",
        "kpi_policies_hint": "விருப்பங்கள்",
        "kpi_pages": "குறியிடப்பட்ட பக்கங்கள்",
        "kpi_pages_hint": "பக்கங்களைக் காண்க",
        "kpi_chunks": "வெக்டர் துண்டுகள்",
        "kpi_chunks_hint": "Top-K மாற்றுக",
        "kpi_mode": "செயலில் உள்ள முறை",
        "kpi_mode_hint": "தற்போதைய பதில் முறை",
        "quick_title": "⚡ விரைவு பாலிசி கேள்விகள்",
        "quick_sub": "பொதுவான பாலிசி கேள்விகளை உடனே கேட்க எந்த விருப்பத்தையும் கிளிக் செய்யவும்.",
        "q1_btn": "⏳ காத்திருப்பு காலம்",
        "q1_prompt": "இந்த பாலிசியில் காத்திருப்பு காலம் (waiting period) விதிகள் என்ன?",
        "q2_btn": "🚫 விலக்குகள்",
        "q2_prompt": "இந்த பாலிசியில் உள்ள முக்கிய விலக்குகள் என்ன?",
        "q3_btn": "🏥 அறை வாடகை / வரம்புகள்",
        "q3_prompt": "அறை வாடகை வரம்பு, உப-வரம்பு அல்லது கோ-பேமெண்ட் விதிகள் உள்ளனவா?",
        "q4_btn": "📝 கோரிக்கை (Claim) நடைமுறை",
        "q4_prompt": "கிளைம் நடைமுறை என்ன மற்றும் என்ன ஆவணங்கள் தேவை?",
        "chat_placeholder": "கவரேஜ், விலக்குகள், காத்திருப்பு காலம் அல்லது கிளைம் பற்றி கேளுங்கள்...",
        "sources_label": "📌 மூல விதி & பக்கக் குறிப்புகள்",
        "brief_title": "📋 தானியங்கு பாலிசி சுருக்கம் & சரிபார்ப்புப் பட்டியல்",
        "brief_sub": "பாலிசி PDF-லிருந்து சுருக்கம், விலக்குகள் மற்றும் கிளைம் சரிபார்ப்புப் பட்டியலை உருவாக்கவும்.",
        "brief_empty_title": "இன்னும் எந்த பாலிசியும் ஆய்வு செய்யப்படவில்லை",
        "brief_empty_sub": "பக்கப்பட்டியிலிருந்து PDF பதிவேற்றி பாலிசியை ஆய்வு செய் என்பதைக் கிளிக் செய்யவும்.",
        "brief_btn": "✨ பாலிசி சுருக்கத்தை உருவாக்கு / புதுப்பி",
        "brief_hint": "சுருக்கத்தைக் காண பொத்தானைக் கிளிக் செய்யவும்.",
        "exp_title": "🔎 பக்கவாரியாக பாலிசி உரை & சொல் தேடல்",
        "exp_sub": "முக்கியச் சொற்களால் வடிகட்டவும் அல்லது தேவைப்படும்போது பக்கத்தை விரிக்கவும்.",
        "exp_empty_title": "பாலிசி பக்கங்கள் எதுவும் இல்லை",
        "exp_empty_sub": "பக்கங்களைக் காண PDF பதிவேற்றி ஆய்வு செய்யவும்.",
        "exp_file_lbl": "பாலிசி கோப்பைத் தேர்ந்தெடுக்கவும்",
        "exp_page_lbl": "பக்க எண்ணைத் தேர்ந்தெடுக்கவும்",
        "exp_kw_lbl": "முக்கியச் சொல் வடிகட்டி",
        "exp_kw_ph": "எ.கா. exclusion, claim, maternity",
        "export_btn": "📥 அறிக்கையைப் பதிவிறக்கு (PDF)",
        "box_options_title": "🎛️ உரையாடல் பெட்டி விருப்பங்கள்",
        "history_title": "🕒 சேமிக்கப்பட்ட அமர்வு & கேள்வி-பதில் வரலாறு",
        "history_empty": "இன்னும் எந்த வரலாறும் சேமிக்கப்படவில்லை.",
    },
    "Telugu": {
        "hero_title": "🩺 InsureEase AI — హెల్త్ ఇన్సూరెన్స్ పాలసీ డాష్‌బోర్డ్",
        "hero_sub": "Groq AI + LangChain + FAISS • హెల్త్ పాలసీ ప్రశ్నోత్తరాలు, సారాంశం & పేజీ నిర్ధారణ",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 పాలసీ ప్రశ్నోత్తరాలు (Q&A)",
        "view_brief": "📋 పాలసీ సారాంశం & చెక్‌లిస్ట్",
        "view_explorer": "🔎 పేజీ నిబంధన అన్వేషణ",
        "upload_header": "📄 పాలసీ PDF అప్‌లోడ్ చేయండి",
        "analyze_btn": "⚡ పాలసీని విశ్లేషించండి",
        "controls_header": "⚙️ అసిస్టెంట్ నియంత్రణలు",
        "lang_label": "🌐 యాప్ & సమాధాన భాష",
        "mode_label": "🎛️ క్లిక్ చేయదగిన రెస్పాన్స్ మోడ్ బాక్స్‌లు",
        "topk_label": "📑 సందర్భ భాగాలు (Top-K Chunks)",
        "clear_btn": "🗑️ చాట్ క్లియర్ చేయండి",
        "kpi_policies": "లోడ్ చేసిన పాలసీలు",
        "kpi_policies_hint": "ఆప్షన్లు",
        "kpi_pages": "ఇండెక్స్ చేసిన పేజీలు",
        "kpi_pages_hint": "పేజీలు చూడండి",
        "kpi_chunks": "వెక్టార్ చంక్స్",
        "kpi_chunks_hint": "Top-K మార్చండి",
        "kpi_mode": "క్రియాశీల మోడ్",
        "kpi_mode_hint": "ప్రస్తుత సమాధాన శైలి",
        "quick_title": "⚡ తక్షణ పాలసీ ప్రశ్నలు",
        "quick_sub": "సాధారణ సందేహాలను వెంటనే అడగడానికి ఏదైనా బటన్‌పై క్లిక్ చేయండి.",
        "q1_btn": "⏳ నిరీక్షణ వ్యవధి",
        "q1_prompt": "ఈ పాలసీలో నిరీక్షణ వ్యవధి (waiting period) నియమాలు ఏమిటి?",
        "q2_btn": "🚫 మినహాయింపులు",
        "q2_prompt": "ఈ పాలసీలో ముఖ్యమైన మినహాయింపులు (exclusions) ఏమిటి?",
        "q3_btn": "🏥 గది అద్దె / పరిమితులు",
        "q3_prompt": "గది అద్దె పరిమితి, సబ్-లిమిట్ లేదా కో-పేమెంట్ నియమాలు ఉన్నాయా?",
        "q4_btn": "📝 క్లెయిమ్ ప్రక్రియ",
        "q4_prompt": "క్లెయిమ్ ప్రక్రియ ఏమిటి మరియు ఏ పత్రాలు అవసరం?",
        "chat_placeholder": "కవరేజ్, మినహాయింపులు, నిరీక్షణ వ్యవధి లేదా క్లెయిమ్ గురించి అడగండి...",
        "sources_label": "📌 మూల నిబంధన & పేజీ సూచనలు",
        "brief_title": "📋 స్వయంచాలక పాలసీ సారాంశం & చెక్‌లిస్ట్",
        "brief_sub": "పాలసీ PDF నుండి సారాంశం, మినహాయింపులు మరియు క్లెయిమ్ చెక్‌లిస్ట్ రూపొందించండి.",
        "brief_empty_title": "ఇంకా ఏ పాలసీని విశ్లేషించలేదు",
        "brief_empty_sub": "సైడ్‌బార్ నుండి PDF అప్‌లోడ్ చేసి పాలసీని విశ్లేషించండి క్లిక్ చేయండి.",
        "brief_btn": "✨ పాలసీ సారాంశం రూపొందించండి / రిఫ్రెష్ చేయండి",
        "brief_hint": "సారాంశం కోసం బటన్‌పై క్లిక్ చేయండి.",
        "exp_title": "🔎 పేజీల వారీగా పాలసీ టెక్స్ట్ & పద శోధన",
        "exp_sub": "కీవర్డ్‌తో పంక్తులను ఫిల్టర్ చేయండి లేదా అవసరమైనప్పుడు పేజీని విస్తరించండి.",
        "exp_empty_title": "పాలసీ పేజీలు అందుబాటులో లేవు",
        "exp_empty_sub": "పేజీలు చూడటానికి PDF అప్‌లోడ్ చేసి విశ్లేషించండి.",
        "exp_file_lbl": "పాలసీ ఫైల్ ఎంచుకోండి",
        "exp_page_lbl": "పేజీ సంఖ్య ఎంచుకోండి",
        "exp_kw_lbl": "కీవర్డ్ ఫిల్టర్",
        "exp_kw_ph": "ఉదా. exclusion, claim, maternity",
        "export_btn": "📥 రిపోర్ట్ డౌన్‌లోడ్ చేయండి (PDF)",
        "box_options_title": "🎛️ డైలాగ్ బాక్స్ ఎంపికలు",
        "history_title": "🕒 సేవ్ చేసిన సెషన్ & ప్రశ్నోత్తర చరిత్ర",
        "history_empty": "ఇంకా ఎటువంటి చరిత్ర సేవ్ చేయబడలేదు.",
    },
    "Bengali": {
        "hero_title": "🩺 InsureEase AI — হেলথ ইন্স্যুরেন্স পলিসি ড্যাশবোর্ড",
        "hero_sub": "Groq AI + LangChain + FAISS • হেলথ পলিসি প্রশ্নোত্তর, সারসংক্ষেপ ও পৃষ্ঠা যাচাই",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 পলিসি প্রশ্নোত্তর (Q&A)",
        "view_brief": "📋 পলিসি সারসংক্ষেপ ও চেকলিস্ট",
        "view_explorer": "🔎 পৃষ্ঠা ধারা এক্সপ্লোরার",
        "upload_header": "📄 পলিসি PDF আপলোড করুন",
        "analyze_btn": "⚡ পলিসি বিশ্লেষণ করুন",
        "controls_header": "⚙️ অ্যাসিস্ট্যান্ট নিয়ন্ত্রণ",
        "lang_label": "🌐 অ্যাপ ও উত্তরের ভাষা",
        "mode_label": "🎛️ ক্লিকযোগ্য রেসপন্স মোড বক্স",
        "topk_label": "📑 প্রাসঙ্গিক অংশ (Top-K Chunks)",
        "clear_btn": "🗑️ চ্যাট মুছুন",
        "kpi_policies": "লোড হওয়া পলিসি",
        "kpi_policies_hint": "অপশন দেখুন",
        "kpi_pages": "ইনডেক্স করা পৃষ্ঠা",
        "kpi_pages_hint": "পৃষ্ঠা দেখুন",
        "kpi_chunks": "ভেক্টর চাঙ্কস",
        "kpi_chunks_hint": "Top-K বদলান",
        "kpi_mode": "সক্রিয় মোড",
        "kpi_mode_hint": "বর্তমান উত্তর ধরণ",
        "quick_title": "⚡ দ্রুত পলিসি প্রশ্ন",
        "quick_sub": "সাধারণ প্রশ্ন সহজে করতে যেকোনো অপশনে ক্লিক করুন।",
        "q1_btn": "⏳ অপেক্ষার সময়কাল",
        "q1_prompt": "এই পলিসিতে অপেক্ষার সময়কাল (waiting period) নিয়ম কী?",
        "q2_btn": "🚫 বাদ দেওয়া বিষয়সমূহ",
        "q2_prompt": "এই পলিসিতে প্রধান বাদ দেওয়া বিষয় বা শর্তাবলি কী কী?",
        "q3_btn": "🏥 রুম ভাড়া / সীমা",
        "q3_prompt": "রুম ভাড়ার সীমা, সাব-লিমিট বা কো-পেমেন্ট নিয়ম আছে কি?",
        "q4_btn": "📝 ক্লেইম প্রক্রিয়া",
        "q4_prompt": "ক্লেইম প্রক্রিয়া কী এবং কী কী নথি প্রয়োজন?",
        "chat_placeholder": "কভারেজ, বাদ দেওয়া বিষয়, অপেক্ষার সময় বা ক্লেইম নিয়ে প্রশ্ন করুন...",
        "sources_label": "📌 উৎস ধারা ও পৃষ্ঠা তথ্য",
        "brief_title": "📋 স্বয়ংক্রিয় পলিসি সারসংক্ষেপ ও চেকলিস্ট",
        "brief_sub": "পলিসি PDF থেকে সারসংক্ষেপ, বাদ দেওয়া বিষয় এবং ক্লেইম চেকলিস্ট তৈরি করুন।",
        "brief_empty_title": "এখনও কোনো পলিসি বিশ্লেষণ করা হয়নি",
        "brief_empty_sub": "সাইডবার থেকে PDF আপলোড করে পলিসি বিশ্লেষণ করুন ক্লিক করুন।",
        "brief_btn": "✨ পলিসি সারসংক্ষেপ তৈরি / রিফ্রেশ করুন",
        "brief_hint": "সারসংক্ষেপ দেখতে বোতামে ক্লিক করুন।",
        "exp_title": "🔎 পৃষ্ঠা অনুযায়ী পলিসি টেক্সট ও শব্দ অনুসন্ধান",
        "exp_sub": "কীওয়ার্ড দিয়ে লাইন ফিল্টার করুন অথবা প্রয়োজনে পৃষ্ঠা প্রসারিত করুন।",
        "exp_empty_title": "কোনো পলিসি পৃষ্ঠা নেই",
        "exp_empty_sub": "পৃষ্ঠা দেখতে PDF আপলোড করে বিশ্লেষণ করুন।",
        "exp_file_lbl": "পলিসি ফাইল নির্বাচন করুন",
        "exp_page_lbl": "পৃষ্ঠা নম্বর নির্বাচন করুন",
        "exp_kw_lbl": "কীওয়ার্ড ফিল্টার",
        "exp_kw_ph": "যেমন: exclusion, claim, maternity",
        "export_btn": "📥 রিপোর্ট ডাউনলোড করুন (PDF)",
        "box_options_title": "🎛️ ডায়ালগ বক্স অপশন",
        "history_title": "🕒 সংরক্ষিত সেশন ও প্রশ্নোত্তর ইতিহাস",
        "history_empty": "এখনও কোনো ইতিহাস সংরক্ষিত হয়নি।",
    },
    "Kannada": {
        "hero_title": "🩺 InsureEase AI — ಹೆಲ್ತ್ ಇನ್ಶೂರೆನ್ಸ್ ಪಾಲಿಸಿ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್",
        "hero_sub": "Groq AI + LangChain + FAISS • ಹೆಲ್ತ್ ಪಾಲಿಸಿ ಪ್ರಶ್ನೋತ್ತರ, ಸಾರಾಂಶ ಮತ್ತು ಪುಟ ಪರಿಶೀಲನೆ",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 ಪಾಲಿಸಿ ಪ್ರಶ್ನೋತ್ತರ (Q&A)",
        "view_brief": "📋 ಪಾಲಿಸಿ ಸಾರಾಂಶ ಮತ್ತು ಚೆಕ್‌ಲಿಸ್ಟ್",
        "view_explorer": "🔎 ಪುಟ ನಿಯಮ ಅನ್ವೇಷಕ",
        "upload_header": "📄 ಪಾಲಿಸಿ PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        "analyze_btn": "⚡ ಪಾಲಿಸಿ ವಿಶ್ಲೇಷಿಸಿ",
        "controls_header": "⚙️ ಸಹಾಯಕ ನಿಯಂತ್ರಣಗಳು",
        "lang_label": "🌐 ಆ್ಯಪ್ ಮತ್ತು ಉತ್ತರದ ಭಾಷೆ",
        "mode_label": "🎛️ ಕ್ಲಿಕ್ ಮಾಡಬಹುದಾದ ರೆಸ್ಪಾನ್ಸ್ ಮೋಡ್ ಬಾಕ್ಸ್‌ಗಳು",
        "topk_label": "📑 ಸಂದರ್ಭ ವಿಭಾಗಗಳು (Top-K Chunks)",
        "clear_btn": "🗑️ ಚಾಟ್ ತೆರವುಗೊಳಿಸಿ",
        "kpi_policies": "ಲೋಡ್ ಆದ ಪಾಲಿಸಿಗಳು",
        "kpi_policies_hint": "ಆಯ್ಕೆಗಳು",
        "kpi_pages": "ಇಂಡೆಕ್ಸ್ ಆದ ಪುಟಗಳು",
        "kpi_pages_hint": "ಪುಟಗಳನ್ನು ನೋಡಿ",
        "kpi_chunks": "ವೆಕ್ಟರ್ ಚಂಕ್ಸ್",
        "kpi_chunks_hint": "Top-K ಬದಲಿಸಿ",
        "kpi_mode": "ಸಕ್ರಿಯ ಮೋಡ್",
        "kpi_mode_hint": "ಪ್ರಸ್ತುತ ಉತ್ತರ ಶೈಲಿ",
        "quick_title": "⚡ ತ್ವರಿತ ಪಾಲಿಸಿ ಪ್ರಶ್ನೆಗಳು",
        "quick_sub": "ಸಾಮಾನ್ಯ ಪ್ರಶ್ನೆಗಳನ್ನು ತಕ್ಷಣ ಕೇಳಲು ಯಾವುದೇ ಆಯ್ಕೆಯನ್ನು ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "q1_btn": "⏳ ಕಾಯುವ ಅವಧಿ",
        "q1_prompt": "ಈ ಪಾಲಿಸಿಯಲ್ಲಿ ಕಾಯುವ ಅವಧಿ (waiting period) ನಿಯಮಗಳೇನು?",
        "q2_btn": "🚫 ಹೊರತುಪಡಿಸಿದ ಅಂಶಗಳು",
        "q2_prompt": "ಈ ಪಾಲಿಸಿಯಲ್ಲಿ ಪ್ರಮುಖ ಹೊರತುಪಡಿಕೆಗಳು (exclusions) ಯಾವುವು?",
        "q3_btn": "🏥 ಕೊಠಡಿ ಬಾಡಿಗೆ / ಮಿತಿಗಳು",
        "q3_prompt": "ಕೊಠಡಿ ಬಾಡಿಗೆ ಮಿತಿ, ಸಬ್-ಲಿಮಿಟ್ ಅಥವಾ ಕೋ-ಪೇಮೆಂಟ್ ನಿಯಮಗಳಿವೆಯೇ?",
        "q4_btn": "📝 ಕ್ಲೈಮ್ ಪ್ರಕ್ರಿಯೆ",
        "q4_prompt": "ಕ್ಲೈಮ್ ಪ್ರಕ್ರಿಯೆ ಏನು ಮತ್ತು ಯಾವ ದಾಖಲೆಗಳು ಬೇಕು?",
        "chat_placeholder": "ಕವರೇಜ್, ಹೊರತುಪಡಿಕೆಗಳು, ಕಾಯುವ ಅವಧಿ ಅಥವಾ ಕ್ಲೈಮ್ ಕುರಿತು ಕೇಳಿ...",
        "sources_label": "📌 ಮೂಲ ನಿಯಮ ಮತ್ತು ಪುಟ ಉಲ್ಲೇಖಗಳು",
        "brief_title": "📋 ಸ್ವಯಂಚಾಲಿತ ಪಾಲಿಸಿ ಸಾರಾಂಶ ಮತ್ತು ಚೆಕ್‌ಲಿಸ್ಟ್",
        "brief_sub": "ಪಾಲಿಸಿ PDF ನಿಂದ ಸಾರಾಂಶ, ಹೊರತುಪಡಿಕೆಗಳು ಮತ್ತು ಕ್ಲೈಮ್ ಚೆಕ್‌ಲಿಸ್ಟ್ ರಚಿಸಿ.",
        "brief_empty_title": "ಇನ್ನೂ ಯಾವುದೇ ಪಾಲಿಸಿ ವಿಶ್ಲೇಷಿಸಲಾಗಿಲ್ಲ",
        "brief_empty_sub": "ಸೈಡ್‌ಬಾರ್‌ನಿಂದ PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಪಾಲಿಸಿ ವಿಶ್ಲೇಷಿಸಿ ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "brief_btn": "✨ ಪಾಲಿಸಿ ಸಾರಾಂಶ ರಚಿಸಿ / ರಿಫ್ರೆಶ್ ಮಾಡಿ",
        "brief_hint": "ಸಾರಾಂಶಕ್ಕಾಗಿ ಬಟನ್ ಕ್ಲಿಕ್ ಮಾಡಿ.",
        "exp_title": "🔎 ಪುಟವಾರು ಪಾಲಿಸಿ ಪಠ್ಯ ಮತ್ತು ಪದ ಹುಡುಕಾಟ",
        "exp_sub": "ಕೀವರ್ಡ್ ಮೂಲಕ ಸಾಲುಗಳನ್ನು ಫಿಲ್ಟರ್ ಮಾಡಿ ಅಥವಾ ಅಗತ್ಯವಿದ್ದಾಗ ಪುಟ ತೆರೆಯಿರಿ.",
        "exp_empty_title": "ಯಾವುದೇ ಪಾಲಿಸಿ ಪುಟಗಳು ಲಭ್ಯವಿಲ್ಲ",
        "exp_empty_sub": "ಪುಟಗಳನ್ನು ನೋಡಲು PDF ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ವಿಶ್ಲೇಷಿಸಿ.",
        "exp_file_lbl": "ಪಾಲಿಸಿ ಫೈಲ್ ಆಯ್ಕೆಮಾಡಿ",
        "exp_page_lbl": "ಪುಟ ಸಂಖ್ಯೆ ಆಯ್ಕೆಮಾಡಿ",
        "exp_kw_lbl": "ಕೀವರ್ಡ್ ಫಿಲ್ಟರ್",
        "exp_kw_ph": "ಉದಾ. exclusion, claim, maternity",
        "export_btn": "📥 ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ (PDF)",
        "box_options_title": "🎛️ ಡೈಲಾಗ್ ಬಾಕ್ಸ್ ಆಯ್ಕೆಗಳು",
        "history_title": "🕒 ಉಳಿಸಿದ ಸೆಷನ್ ಮತ್ತು ಪ್ರಶ್ನೋತ್ತರ ಇತಿಹಾಸ",
        "history_empty": "ಇನ್ನೂ ಯಾವುದೇ ಇತಿಹಾಸವನ್ನು ಉಳಿಸಲಾಗಿಲ್ಲ.",
    },
    "Malayalam": {
        "hero_title": "🩺 InsureEase AI — ഹെൽത്ത് ഇൻഷുറൻസ് പോളിസി ഡാഷ്‌ബോർഡ്",
        "hero_sub": "Groq AI + LangChain + FAISS • ഹെൽത്ത് പോളിസി ചോദ്യോത്തരങ്ങളും പേജ് പരിശോധനയും",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 പോളിസി ചോദ്യോത്തരങ്ങൾ",
        "view_brief": "📋 പോളിസി സംഗ്രഹം & ചെക്ക്‌ലിസ്റ്റ്",
        "view_explorer": "🔎 പേജ് ക്ലോസ് എക്സ്പ്ലോറർ",
        "upload_header": "📄 പോളിസി PDF അപ്‌ലോഡ് ചെയ്യുക",
        "analyze_btn": "⚡ പോളിസി വിശകലനം ചെയ്യുക",
        "controls_header": "⚙️ അസിസ്റ്റന്റ് നിയന്ത്രണങ്ങൾ",
        "lang_label": "🌐 ആപ്പ് & മറുപടി ഭാഷ",
        "mode_label": "🎛️ ക്ലിക്ക് ചെയ്യാവുന്ന റെസ്പോൺസ് മോഡ് ബോക്സുകൾ",
        "topk_label": "📑 സന്ദർഭ ഭാഗങ്ങൾ (Top-K Chunks)",
        "clear_btn": "🗑️ ചാറ്റ് മായ്ക്കുക",
        "kpi_policies": "ലോഡ് ചെയ്ത പോളിസികൾ",
        "kpi_policies_hint": "ഓപ്ഷനുകൾ",
        "kpi_pages": "ഇൻഡെക്സ് ചെയ്ത പേജുകൾ",
        "kpi_pages_hint": "പേജുകൾ കാണുക",
        "kpi_chunks": "വെക്ടർ ചങ്ക്സ്",
        "kpi_chunks_hint": "Top-K മാറ്റുക",
        "kpi_mode": "സജീവ മോഡ്",
        "kpi_mode_hint": "നിലവിലെ മറുപടി രീതി",
        "quick_title": "⚡ വേഗത്തിലുള്ള പോളിസി ചോദ്യങ്ങൾ",
        "quick_sub": "പൊതുവായ സംശയങ്ങൾ ഉടൻ ചോദിക്കാൻ ഏതെങ്കിലും ഓപ്ഷൻ ക്ലിക്ക് ചെയ്യുക.",
        "q1_btn": "⏳ കാത്തിരിപ്പ് കാലയളവ്",
        "q1_prompt": "ഈ പോളിസിയിലെ കാത്തിരിപ്പ് കാലയളവ് (waiting period) നിയമങ്ങൾ എന്തൊക്കെയാണ്?",
        "q2_btn": "🚫 ഒഴിവാക്കലുകൾ",
        "q2_prompt": "ഈ പോളിസിയിലെ പ്രധാന ഒഴിവാക്കലുകൾ (exclusions) എന്തൊക്കെയാണ്?",
        "q3_btn": "🏥 മുറി വാടക / പരിധികൾ",
        "q3_prompt": "മുറി വാടക പരിധി, സബ്-ലിമിറ്റ് അല്ലെങ്കിൽ കോ-പേയ്‌മെന്റ് നിയമങ്ങൾ ഉണ്ടോ?",
        "q4_btn": "📝 ക്ലെയിം നടപടിക്രമം",
        "q4_prompt": "ക്ലെയിം നടപടിക്രമം എന്താണ്, ഏതൊക്കെ രേഖകൾ ആവശ്യമാണ്?",
        "chat_placeholder": "കവറേജ്, ഒഴിവാക്കലുകൾ, കാത്തിരിപ്പ് കാലയളവ് അല്ലെങ്കിൽ ക്ലെയിമിനെക്കുറിച്ച് ചോദിക്കുക...",
        "sources_label": "📌 ഉറവിട നിബന്ധന & പേജ് വിവരങ്ങൾ",
        "brief_title": "📋 സ്വയമേവയുള്ള പോളിസി സംഗ്രഹം & ചെക്ക്‌ലിസ്റ്റ്",
        "brief_sub": "പോളിസി PDF-ൽ നിന്ന് സംഗ്രഹം, ഒഴിവാക്കലുകൾ, ക്ലെയിം ചെക്ക്‌ലിസ്റ്റ് എന്നിവ തയ്യാറാക്കുക.",
        "brief_empty_title": "പോളിസി ഇതുവരെ വിശകലനം ചെയ്തിട്ടില്ല",
        "brief_empty_sub": "സൈഡ്‌ബാറിൽ നിന്ന് PDF അപ്‌ലോഡ് ചെയ്ത് പോളിസി വിശകലനം ചെയ്യുക ക്ലിക്ക് ചെയ്യുക.",
        "brief_btn": "✨ പോളിസി സംഗ്രഹം തയ്യാറാക്കുക / പുതുക്കുക",
        "brief_hint": "സംഗ്രഹത്തിനായി ബട്ടൺ ക്ലിക്ക് ചെയ്യുക.",
        "exp_title": "🔎 പേജ് തിരിച്ചുള്ള പോളിസി ടെക്സ്റ്റ് & വാക്ക് തിരയൽ",
        "exp_sub": "കീവേഡ് അനുസരിച്ച് വരികൾ ഫിൽട്ടർ ചെയ്യുക അല്ലെങ്കിൽ ആവശ്യമെങ്കിൽ പേജ് തുറക്കുക.",
        "exp_empty_title": "പോളിസി പേജുകൾ ലഭ്യമല്ല",
        "exp_empty_sub": "പേജുകൾ കാണാൻ PDF അപ്‌ലോഡ് ചെയ്ത് വിശകലനം ചെയ്യുക.",
        "exp_file_lbl": "പോളിസി ഫയൽ തിരഞ്ഞെടുക്കുക",
        "exp_page_lbl": "പേജ് നമ്പർ തിരഞ്ഞെടുക്കുക",
        "exp_kw_lbl": "കീവേഡ് ഫിൽട്ടർ",
        "exp_kw_ph": "ഉദാ. exclusion, claim, maternity",
        "export_btn": "📥 റിപ്പോർട്ട് ഡൗൺലോഡ് ചെയ്യുക (PDF)",
        "box_options_title": "🎛️ ഡയലോഗ് ബോക്സ് ഓപ്ഷനുകൾ",
        "history_title": "🕒 സൂക്ഷിച്ച സെഷൻ & ചോദ്യോത്തര ചരിത്രം",
        "history_empty": "ഇതുവരെ ചരിത്രമൊന്നും സൂക്ഷിച്ചിട്ടില്ല.",
    },
    "Punjabi": {
        "hero_title": "🩺 InsureEase AI — ਹੈਲਥ ਇੰਸ਼ੋਰੈਂਸ ਪਾਲਿਸੀ ਡੈਸ਼ਬੋਰਡ",
        "hero_sub": "Groq AI + LangChain + FAISS • ਹੈਲਥ ਪਾਲਿਸੀ ਸਵਾਲ-ਜਵਾਬ, ਸਾਰ ਅਤੇ ਪੰਨਾ ਪੜਤਾਲ",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 ਪਾਲਿਸੀ ਸਵਾਲ-ਜਵਾਬ (Q&A)",
        "view_brief": "📋 ਪਾਲਿਸੀ ਸਾਰ ਅਤੇ ਚੈੱਕਲਿਸਟ",
        "view_explorer": "🔎 ਪੰਨਾ ਕਲਾਜ਼ ਐਕਸਪਲੋਰਰ",
        "upload_header": "📄 ਪਾਲਿਸੀ PDF ਅੱਪਲੋਡ ਕਰੋ",
        "analyze_btn": "⚡ ਪਾਲਿਸੀ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰੋ",
        "controls_header": "⚙️ ਅਸਿਸਟੈਂਟ ਕੰਟਰੋਲ",
        "lang_label": "🌐 ਐਪ ਅਤੇ ਜਵਾਬ ਦੀ ਭਾਸ਼ਾ",
        "mode_label": "🎛️ ਕਲਿੱਕ ਕਰਨ ਯੋਗ ਰਿਸਪਾਂਸ ਮੋਡ ਬਾਕਸ",
        "topk_label": "📑 ਸੰਦਰਭ ਹਿੱਸੇ (Top-K Chunks)",
        "clear_btn": "🗑️ ਚੈਟ ਸਾਫ਼ ਕਰੋ",
        "kpi_policies": "ਲੋਡ ਕੀਤੀਆਂ ਪਾਲਿਸੀਆਂ",
        "kpi_policies_hint": "ਵਿਕਲਪ ਦੇਖੋ",
        "kpi_pages": "ਇੰਡੈਕਸ ਕੀਤੇ ਪੰਨੇ",
        "kpi_pages_hint": "ਪੰਨੇ ਦੇਖੋ",
        "kpi_chunks": "ਵੈਕਟਰ ਚੰਕਸ",
        "kpi_chunks_hint": "Top-K ਬਦਲੋ",
        "kpi_mode": "ਸਰਗਰਮ ਮੋਡ",
        "kpi_mode_hint": "ਮੌਜੂਦਾ ਜਵਾਬ ਸ਼ੈਲੀ",
        "quick_title": "⚡ ਤੇਜ਼ ਪਾਲਿਸੀ ਸਵਾਲ",
        "quick_sub": "ਆਮ ਸਵਾਲ ਤੁਰੰਤ ਪੁੱਛਣ ਲਈ ਕਿਸੇ ਵੀ ਵਿਕਲਪ 'ਤੇ ਕਲਿੱਕ ਕਰੋ।",
        "q1_btn": "⏳ ਉਡੀਕ ਸਮਾਂ (Waiting)",
        "q1_prompt": "ਇਸ ਪਾਲਿਸੀ ਵਿੱਚ ਉਡੀਕ ਸਮੇਂ (waiting period) ਦੇ ਕੀ ਨਿਯਮ ਹਨ?",
        "q2_btn": "🚫 ਛੋਟਾਂ / ਬੇਦਖਲੀਆਂ",
        "q2_prompt": "ਇਸ ਪਾਲਿਸੀ ਵਿੱਚ ਮੁੱਖ ਬੇਦਖਲੀਆਂ (exclusions) ਕਿਹੜੀਆਂ ਹਨ?",
        "q3_btn": "🏥 ਕਮਰਾ ਕਿਰਾਇਆ / ਸੀਮਾਵਾਂ",
        "q3_prompt": "ਕੀ ਕਮਰਾ ਕਿਰਾਇਆ ਸੀਮਾ, ਸਬ-ਲਿਮਿਟ ਜਾਂ ਕੋ-ਪੇਮੈਂਟ ਨਿਯਮ ਹਨ?",
        "q4_btn": "📝 ਕਲੇਮ ਪ੍ਰਕਿਰਿਆ",
        "q4_prompt": "ਕਲੇਮ ਪ੍ਰਕਿਰਿਆ ਕੀ ਹੈ ਅਤੇ ਕਿਹੜੇ ਦਸਤਾਵੇਜ਼ ਚਾਹੀਦੇ ਹਨ?",
        "chat_placeholder": "ਕਵਰੇਜ, ਬੇਦਖਲੀਆਂ, ਉਡੀਕ ਸਮੇਂ ਜਾਂ ਕਲੇਮ ਬਾਰੇ ਪੁੱਛੋ...",
        "sources_label": "📌 ਸਰੋਤ ਨਿਯਮ ਅਤੇ ਪੰਨਾ ਹਵਾਲੇ",
        "brief_title": "📋 ਆਟੋਮੈਟਿਕ ਪਾਲਿਸੀ ਸਾਰ ਅਤੇ ਚੈੱਕਲਿਸਟ",
        "brief_sub": "ਪਾਲਿਸੀ PDF ਤੋਂ ਸਾਰ, ਬੇਦਖਲੀਆਂ ਅਤੇ ਕਲੇਮ ਚੈੱਕਲਿਸਟ ਬਣਾਓ।",
        "brief_empty_title": "ਅਜੇ ਕੋਈ ਪਾਲਿਸੀ ਵਿਸ਼ਲੇਸ਼ਣ ਨਹੀਂ ਹੋਈ",
        "brief_empty_sub": "ਸਾਈਡਬਾਰ ਤੋਂ PDF ਅੱਪਲੋਡ ਕਰੋ ਅਤੇ ਪਾਲਿਸੀ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰੋ 'ਤੇ ਕਲਿੱਕ ਕਰੋ।",
        "brief_btn": "✨ ਪਾਲਿਸੀ ਸਾਰ ਬਣਾਓ / ਤਾਜ਼ਾ ਕਰੋ",
        "brief_hint": "ਸਾਰ ਅਤੇ ਚੈੱਕਲਿਸਟ ਲਈ ਬਟਨ ਦਬਾਓ।",
        "exp_title": "🔎 ਪੰਨੇ ਅਨੁਸਾਰ ਪਾਲਿਸੀ ਟੈਕਸਟ ਅਤੇ ਸ਼ਬਦ ਖੋਜ",
        "exp_sub": "ਕੀਵਰਡ ਨਾਲ ਲਾਈਨਾਂ ਫਿਲਟਰ ਕਰੋ ਜਾਂ ਲੋੜ ਪੈਣ 'ਤੇ ਪੰਨਾ ਖੋਲ੍ਹੋ।",
        "exp_empty_title": "ਕੋਈ ਪਾਲਿਸੀ ਪੰਨੇ ਉਪਲਬਧ ਨਹੀਂ ਹਨ",
        "exp_empty_sub": "ਪੰਨੇ ਦੇਖਣ ਲਈ PDF ਅੱਪਲੋਡ ਕਰਕੇ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰੋ।",
        "exp_file_lbl": "ਪਾਲਿਸੀ ਫਾਈਲ ਚੁਣੋ",
        "exp_page_lbl": "ਪੰਨਾ ਨੰਬਰ ਚੁਣੋ",
        "exp_kw_lbl": "ਕੀਵਰਡ ਫਿਲਟਰ",
        "exp_kw_ph": "ਜਿਵੇਂ: exclusion, claim, maternity",
        "export_btn": "📥 ਰਿਪੋਰਟ ਡਾਊਨਲੋਡ ਕਰੋ (PDF)",
        "box_options_title": "🎛️ ਡਾਇਲॉग ਬਾਕਸ ਵਿਕਲਪ",
        "history_title": "🕒 ਸਾਂਭਿਆ ਸੈਸ਼ਨ ਅਤੇ ਸਵਾਲ-ਜਵਾਬ ਇਤਿਹਾਸ",
        "history_empty": "ਅਜੇ ਕੋਈ ਇਤਿਹਾਸ ਸਾਂਭਿਆ ਨਹੀਂ ਗਿਆ।",
    },
    "Spanish": {
        "hero_title": "🩺 InsureEase AI — Panel de Pólizas de Seguro de Salud",
        "hero_sub": "Groq AI + LangChain + FAISS • Panel de salud multipágina, preguntas por cláusula y verificación por página",
        "back_to_dash": "← Dashboard",
        "view_chat": "💬 Chat de Póliza (Q&A)",
        "view_brief": "📋 Resumen y Lista de Verificación",
        "view_explorer": "🔎 Explorador de Cláusulas por Página",
        "upload_header": "📄 Subir PDF(s) de Póliza",
        "analyze_btn": "⚡ Analizar Póliza",
        "controls_header": "⚙️ Controles del Asistente",
        "lang_label": "🌐 Idioma de la App y Respuesta",
        "mode_label": "🎛️ Cajas de Modo de Respuesta Clicables",
        "topk_label": "📑 Fragmentos Recuperados (Top-K Chunks)",
        "clear_btn": "🗑️ Limpiar Chat",
        "kpi_policies": "Pólizas Cargadas",
        "kpi_policies_hint": "Archivos y atajos",
        "kpi_pages": "Páginas Indexadas",
        "kpi_pages_hint": "Ver páginas",
        "kpi_chunks": "Fragmentos Vectoriales",
        "kpi_chunks_hint": "Ajustar Top-K",
        "kpi_mode": "Modo Activo",
        "kpi_mode_hint": "Estilo actual",
        "quick_title": "⚡ Consultas Rápidas de Póliza",
        "quick_sub": "Haz clic en cualquier opción para consultar dudas frecuentes al instante.",
        "q1_btn": "⏳ Períodos de Espera",
        "q1_prompt": "¿Cuáles son los períodos de espera mencionados en esta póliza?",
        "q2_btn": "🚫 Exclusiones",
        "q2_prompt": "¿Cuáles son las principales exclusiones o conceptos no cubiertos?",
        "q3_btn": "🏥 Habitación / Límites",
        "q3_prompt": "¿Existen límites de habitación, sublímites o copagos?",
        "q4_btn": "📝 Proceso de Reclamo",
        "q4_prompt": "¿Cuál es el proceso de reclamo y qué documentos se requieren?",
        "chat_placeholder": "Pregunta sobre cobertura, exclusiones, períodos de espera o reclamos...",
        "sources_label": "📌 Referencias de Cláusula y Página",
        "brief_title": "📋 Resumen Automático y Lista de Verificación",
        "brief_sub": "Genera un resumen estructurado de cobertura, exclusiones y pasos de reclamo.",
        "brief_empty_title": "Aún no se ha analizado ninguna póliza",
        "brief_empty_sub": "Sube un PDF en la barra lateral y haz clic en Analizar Póliza.",
        "brief_btn": "✨ Generar / Actualizar Resumen",
        "brief_hint": "Haz clic en Generar / Actualizar Resumen para ver el análisis.",
        "exp_title": "🔎 Texto de Póliza por Página y Búsqueda",
        "exp_sub": "Filtra líneas por palabra clave o expande una página solo cuando lo necesites.",
        "exp_empty_title": "No hay páginas de póliza disponibles",
        "exp_empty_sub": "Sube un PDF y haz clic en Analizar Póliza para ver las páginas.",
        "exp_file_lbl": "Seleccionar Archivo de Póliza",
        "exp_page_lbl": "Seleccionar Número de Página",
        "exp_kw_lbl": "Filtrar por Palabra Clave",
        "exp_kw_ph": "ej. exclusion, claim, maternity",
        "export_btn": "📥 Descargar Reporte (PDF)",
        "box_options_title": "🎛️ Opciones del Cuadro de Diálogo",
        "history_title": "🕒 Historial Guardado de Sesión y Q&A",
        "history_empty": "Aún no hay historial guardado.",
    },
}

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(165deg, #f0f9ff 0%, #f8fafc 48%, #f0fdfa 100%);
            color: #0f172a;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border-right: 1px solid #cbd5e1;
        }
        .hero-box {
            background: linear-gradient(125deg, #0f172a 0%, #1d4ed8 55%, #0d9488 100%);
            color: #ffffff;
            padding: 1.35rem 1.7rem;
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.22);
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.05rem;
            transition: transform 0.2s ease;
        }
        .hero-box:hover {
            transform: translateY(-1px);
        }
        .hero-box h2 {
            margin: 0 0 0.28rem 0;
            font-size: 1.62rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .hero-box p {
            margin: 0;
            color: #ccfbf1;
            font-size: 0.93rem;
        }
        .panel-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.25rem;
        }
        .panel-muted {
            font-size: 0.88rem;
            color: #475569;
            margin-bottom: 0.5rem;
        }
        .square-card {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #cbd5e1;
            border-top: 4px solid #0d9488;
            border-radius: 16px;
            padding: 1.18rem 1.25rem;
            min-height: 178px;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.75rem;
            transition: all 0.2s ease;
        }
        .square-card:hover {
            border-color: #1d4ed8;
            box-shadow: 0 12px 24px rgba(29, 78, 216, 0.10);
            transform: translateY(-2px);
        }
        .square-card-title {
            font-size: 1.03rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.55rem;
        }
        .square-card-meta {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.36rem;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #1d4ed8 0%, #0d9488 100%);
            border: none;
            color: #ffffff;
            font-weight: 600;
            border-radius: 11px;
            box-shadow: 0 6px 14px rgba(13, 148, 136, 0.22);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.06);
            color: #ffffff;
        }
        .stButton > button[kind="secondary"],
        .stButton > button {
            border-radius: 12px;
            border: 1px solid #cbd5e1;
            background-color: #ffffff;
            color: #0f172a;
            font-weight: 500;
            white-space: pre-line !important;
            line-height: 1.35 !important;
            padding-top: 0.62rem !important;
            padding-bottom: 0.62rem !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
            transition: all 0.18s ease;
        }
        .stButton > button:hover {
            border-color: #0d9488;
            color: #0f766e;
            background-color: #f0fdfa;
            transform: translateY(-1px);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "pages_by_file" not in st.session_state:
    st.session_state.pages_by_file = {}
if "stats" not in st.session_state:
    st.session_state.stats = {"files_count": 0, "pages_count": 0, "chunks_count": 0}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_history" not in st.session_state:
    st.session_state.session_history = []
if "policy_brief" not in st.session_state:
    st.session_state.policy_brief = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "selected_dialogue_box" not in st.session_state:
    st.session_state.selected_dialogue_box = None
if "current_page" not in st.session_state:
    st.session_state.current_page = "dashboard"
if "active_mode" not in st.session_state:
    st.session_state.active_mode = MODE_CHOICES[0]
if "topk_slider" not in st.session_state:
    st.session_state.topk_slider = 4
if "last_applied_language" not in st.session_state:
    st.session_state.last_applied_language = "Hinglish"


def _record_history(question_str: str, answer_str: str, mode_str: str, lang_str: str):
    st.session_state.session_history.append(
        {
            "question": question_str,
            "answer": answer_str,
            "mode": mode_str,
            "language": lang_str,
        }
    )


def _sanitize_pdf_line(text: str) -> str:
    cleaned = re.sub(r"[#*_`>~]+", "", text)
    normalized = unicodedata.normalize("NFKD", cleaned)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_only).strip()


def _wrap_pdf_lines(raw_text: str, max_chars: int = 88) -> list[str]:
    lines_out: list[str] = []
    for para in raw_text.splitlines():
        s = _sanitize_pdf_line(para)
        if not s:
            if lines_out and lines_out[-1] != "":
                lines_out.append("")
            continue
        while len(s) > max_chars:
            split_idx = s.rfind(" ", 0, max_chars)
            if split_idx <= 0:
                split_idx = max_chars
            lines_out.append(s[:split_idx].rstrip())
            s = s[split_idx:].lstrip()
        lines_out.append(s)
    while lines_out and lines_out[-1] == "":
        lines_out.pop()
    return lines_out


def _build_session_pdf_bytes(
    lang_val: str,
    brief_val: str | None,
    msgs_list: list[dict],
    hist_list: list[dict],
    mode_val: str = "",
    top_k_val: int = 4,
    loaded_files: list[str] | None = None,
) -> bytes:
    doc = fitz.open()
    page_w, page_h = 595, 842  # A4
    margin_x = 46
    top_banner_h = 74
    content_top_y = top_banner_h + 24
    content_bottom_y = page_h - 54
    line_h = 14.5

    safe_lang = _sanitize_pdf_line(lang_val) or "English"
    safe_mode = _sanitize_pdf_line(mode_val) or "Standard"
    files_display = ", ".join(_sanitize_pdf_line(f) for f in (loaded_files or [])) or "None uploaded"

    # Blocks: list of tuples (kind, text, indent)
    # kind: "section", "sub", "body", "meta", "divider", "spacer"
    blocks: list[tuple[str, str, int]] = []

    blocks.append(("meta", f"Language: {safe_lang}   |   Response Mode: {safe_mode}   |   Context Chunks (Top-K): {top_k_val}", 0))
    blocks.append(("meta", f"Loaded Policies: {files_display}   |   Saved Q&A Entries: {len(hist_list)}", 0))
    blocks.append(("divider", "", 0))
    blocks.append(("spacer", "", 0))

    if brief_val:
        blocks.append(("section", "1. EXECUTIVE POLICY BRIEF & VERIFICATION SUMMARY", 0))
        blocks.append(("spacer", "", 0))
        for ln in _wrap_pdf_lines(brief_val, max_chars=86):
            if ln == "":
                blocks.append(("spacer", "", 0))
            elif ln.endswith(":") and len(ln) < 62:
                blocks.append(("sub", ln, 0))
            else:
                blocks.append(("body", ln, 0))
        blocks.append(("spacer", "", 0))
        blocks.append(("divider", "", 0))
        blocks.append(("spacer", "", 0))

    if msgs_list:
        sec_num = "2" if brief_val else "1"
        blocks.append(("section", f"{sec_num}. CURRENT CHAT CONSULTATION TRANSCRIPT", 0))
        blocks.append(("spacer", "", 0))
        turn_idx = 0
        for m in msgs_list:
            role = (m.get("role") or "user").lower()
            txt_lines = _wrap_pdf_lines(m.get("content", ""), max_chars=82)
            if not txt_lines:
                continue
            if role == "user":
                turn_idx += 1
                blocks.append(("sub", f"Query #{turn_idx}:", 0))
                for ln in txt_lines:
                    blocks.append(("body", ln, 10))
                blocks.append(("spacer", "", 0))
            else:
                blocks.append(("sub", f"Assistant Response #{max(1, turn_idx)}:", 0))
                for ln in txt_lines:
                    blocks.append(("body", ln, 10))
                if m.get("sources"):
                    src_refs = []
                    for s in m["sources"][:4]:
                        src_name = _sanitize_pdf_line(str(s.get("source", "")))
                        pg_no = _sanitize_pdf_line(str(s.get("page", "")))
                        if src_name or pg_no:
                            src_refs.append(f"{src_name} (p.{pg_no})".strip())
                    if src_refs:
                        blocks.append(("meta", "References: " + " • ".join(src_refs), 10))
                blocks.append(("spacer", "", 0))
        blocks.append(("divider", "", 0))
        blocks.append(("spacer", "", 0))

    if hist_list:
        sec_num = str((1 if brief_val else 0) + (1 if msgs_list else 0) + 1)
        blocks.append(("section", f"{sec_num}. SAVED DASHBOARD SESSION & Q&A ARCHIVE", 0))
        blocks.append(("spacer", "", 0))
        for idx, item in enumerate(hist_list, start=1):
            item_lang = _sanitize_pdf_line(item.get("language", "")) or safe_lang
            item_mode = _sanitize_pdf_line(item.get("mode", "")) or safe_mode
            q_lines = _wrap_pdf_lines(item.get("question", ""), max_chars=82) or ["[Question]"]
            a_lines = _wrap_pdf_lines(item.get("answer", ""), max_chars=82) or ["[No response recorded]"]

            blocks.append(("sub", f"Entry #{idx}  [{item_lang} | {item_mode}]", 0))
            blocks.append(("body", "Q: " + q_lines[0], 8))
            for ql in q_lines[1:]:
                blocks.append(("body", "   " + ql, 8))
            blocks.append(("body", "A:", 8))
            for al in a_lines:
                if al == "":
                    blocks.append(("spacer", "", 0))
                else:
                    blocks.append(("body", al, 14))
            blocks.append(("spacer", "", 0))

    if not brief_val and not msgs_list and not hist_list:
        blocks.append(("section", "SESSION REPORT SUMMARY", 0))
        blocks.append(("spacer", "", 0))
        blocks.append(("body", "No policy brief, active chat transcript, or saved Q&A history is available yet.", 0))
        blocks.append(("body", "Upload a health insurance policy PDF, run an analysis or query, and export again.", 0))

    # Paginate cleanly so subheadings aren't orphaned at page bottom
    pages_blocks: list[list[tuple[str, str, int]]] = []
    curr_page_blocks: list[tuple[str, str, int]] = []
    curr_y = content_top_y

    def _block_height(k: str) -> float:
        if k == "section":
            return 22.0
        if k == "sub":
            return 17.0
        if k == "meta":
            return 14.0
        if k == "divider":
            return 10.0
        if k == "spacer":
            return 9.0
        return line_h

    i = 0
    while i < len(blocks):
        k, txt, ind = blocks[i]
        h = _block_height(k)
        # Keep section/sub header attached to at least one following content line
        needed_h = h + (line_h if (k in ("section", "sub") and i + 1 < len(blocks)) else 0.0)
        if curr_page_blocks and (curr_y + needed_h > content_bottom_y):
            pages_blocks.append(curr_page_blocks)
            curr_page_blocks = []
            curr_y = content_top_y
        if not curr_page_blocks and k in ("spacer", "divider"):
            i += 1
            continue
        curr_page_blocks.append((k, txt, ind))
        curr_y += h
        i += 1

    if curr_page_blocks:
        pages_blocks.append(curr_page_blocks)
    if not pages_blocks:
        pages_blocks.append([("body", "InsureEase AI Session Report", 0)])

    total_pages = len(pages_blocks)

    for p_idx, p_blocks in enumerate(pages_blocks, start=1):
        page = doc.new_page(width=page_w, height=page_h)

        # Header Banner (Navy -> Teal accent)
        page.draw_rect(fitz.Rect(0, 0, page_w, top_banner_h), color=(0.06, 0.09, 0.16), fill=(0.06, 0.09, 0.16))
        page.draw_rect(fitz.Rect(0, top_banner_h - 4, page_w, top_banner_h), color=(0.05, 0.58, 0.53), fill=(0.05, 0.58, 0.53))
        page.insert_text((margin_x, 30), "INSUREEASE AI — HEALTH INSURANCE POLICY REPORT", fontsize=14, fontname="hebo", color=(1, 1, 1))
        page.insert_text(
            (margin_x, 50),
            "Policy Intelligence • Clause Verification • Session & Q&A Summary",
            fontsize=9.5,
            fontname="helv",
            color=(0.8, 0.99, 0.95),
        )

        # Render blocks
        y = content_top_y
        for k, txt, ind in p_blocks:
            x = margin_x + ind
            if k == "section":
                page.draw_rect(fitz.Rect(margin_x, y - 12, page_w - margin_x, y + 5), color=(0.88, 0.95, 0.94), fill=(0.88, 0.95, 0.94))
                page.draw_rect(fitz.Rect(margin_x, y - 12, margin_x + 4, y + 5), color=(0.05, 0.58, 0.53), fill=(0.05, 0.58, 0.53))
                page.insert_text((margin_x + 10, y), txt, fontsize=10.5, fontname="hebo", color=(0.06, 0.25, 0.45))
                y += 22.0
            elif k == "sub":
                page.insert_text((x, y), txt, fontsize=10, fontname="hebo", color=(0.09, 0.13, 0.20))
                y += 17.0
            elif k == "meta":
                if txt:
                    page.insert_text((x, y), txt, fontsize=8.8, fontname="helv", color=(0.28, 0.34, 0.41))
                y += 14.0
            elif k == "divider":
                page.draw_line((margin_x, y), (page_w - margin_x, y), color=(0.80, 0.84, 0.88), width=0.8)
                y += 10.0
            elif k == "spacer":
                y += 9.0
            else:
                if txt:
                    page.insert_text((x, y), txt, fontsize=9.8, fontname="helv", color=(0.12, 0.16, 0.22))
                y += line_h

        # Footer
        page.draw_line((margin_x, page_h - 36), (page_w - margin_x, page_h - 36), color=(0.82, 0.86, 0.90), width=0.6)
        page.insert_text(
            (margin_x, page_h - 22),
            "InsureEase AI • Generated from uploaded policy clauses for reference",
            fontsize=8.5,
            fontname="helv",
            color=(0.39, 0.45, 0.53),
        )
        page.insert_text(
            (page_w - margin_x - 68, page_h - 22),
            f"Page {p_idx} of {total_pages}",
            fontsize=8.5,
            fontname="hebo",
            color=(0.28, 0.34, 0.41),
        )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _on_box_k_change():
    st.session_state.topk_slider = st.session_state.dlg_k_slider


def _run_chat_turn(query_text: str, mode_val: str, lang_val: str, k_val: int, sources_title: str, empty_err: str):
    if st.session_state.vector_store is None:
        st.error(empty_err)
        return

    st.session_state.messages.append({"role": "user", "content": query_text})
    with st.chat_message("user"):
        st.markdown(query_text)

    with st.chat_message("assistant"):
        with st.spinner("Groq AI..."):
            answer, docs = get_answer(
                st.session_state.vector_store,
                query_text,
                mode=mode_val,
                language=lang_val,
                k=k_val,
            )
            st.markdown(answer)

            source_list = [
                {
                    "source": d.metadata["source"],
                    "page": d.metadata["page"],
                    "snippet": d.page_content,
                }
                for d in docs
            ]

            with st.expander(sources_title):
                for src in source_list:
                    st.markdown(f"**{src['source']} — Page {src['page']}**")
                    st.caption(src["snippet"][:320] + "...")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": source_list,
            "query": query_text,
            "mode": mode_val,
        }
    )
    _record_history(query_text, answer, mode_val, lang_val)


def _trigger_dashboard_query(display_label: str, prompt_text: str, mode_val: str, lang_val: str, k_val: int, empty_msg: str):
    if st.session_state.vector_store is not None:
        answer, docs = get_answer(
            st.session_state.vector_store,
            prompt_text,
            mode=mode_val,
            language=lang_val,
            k=k_val,
        )
        source_list = [
            {
                "source": d.metadata["source"],
                "page": d.metadata["page"],
                "snippet": d.page_content,
            }
            for d in docs
        ]
        user_display_q = f"[{display_label}] {prompt_text}"
        st.session_state.messages.append({"role": "user", "content": user_display_q})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": source_list,
                "query": prompt_text,
                "mode": mode_val,
            }
        )
        _record_history(user_display_q, answer, mode_val, lang_val)
        st.session_state.current_page = "chat"
        st.rerun()
    else:
        st.warning(empty_msg)


def _sync_session_to_language(new_lang: str):
    if st.session_state.last_applied_language == new_lang:
        return
    st.session_state.last_applied_language = new_lang

    if st.session_state.vector_store is not None:
        if st.session_state.policy_brief is not None:
            refreshed_brief, _ = generate_policy_brief(
                st.session_state.vector_store,
                language=new_lang,
            )
            st.session_state.policy_brief = refreshed_brief

        if st.session_state.messages:
            updated_messages = []
            for m in st.session_state.messages:
                if m.get("role") == "assistant" and m.get("query"):
                    refreshed_ans, refreshed_docs = get_answer(
                        st.session_state.vector_store,
                        m["query"],
                        mode=m.get("mode", st.session_state.active_mode),
                        language=new_lang,
                        k=st.session_state.topk_slider,
                    )
                    refreshed_sources = [
                        {
                            "source": d.metadata["source"],
                            "page": d.metadata["page"],
                            "snippet": d.page_content,
                        }
                        for d in refreshed_docs
                    ]
                    updated_messages.append(
                        {
                            "role": "assistant",
                            "content": refreshed_ans,
                            "sources": refreshed_sources,
                            "query": m["query"],
                            "mode": m.get("mode", st.session_state.active_mode),
                        }
                    )
                else:
                    updated_messages.append(m)
            st.session_state.messages = updated_messages


default_lang_idx = SUPPORTED_LANGUAGES.index("Hinglish") if "Hinglish" in SUPPORTED_LANGUAGES else 0

with st.sidebar:
    response_language = st.selectbox(
        UI_TEXT["Hinglish"]["lang_label"],
        SUPPORTED_LANGUAGES,
        index=default_lang_idx,
    )
    _sync_session_to_language(response_language)
    t = UI_TEXT.get(response_language, UI_TEXT["English"])

    st.divider()
    st.markdown(f"### {t['upload_header']}")
    uploaded_files = st.file_uploader(
        "Choose insurance policy PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button(t["analyze_btn"], type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner("Reading pages, creating chunks & indexing FAISS..."):
                vs, pages_map, stats = process_pdfs(uploaded_files)
                st.session_state.vector_store = vs
                st.session_state.pages_by_file = pages_map
                st.session_state.stats = stats
                st.session_state.messages = []
                st.session_state.policy_brief = None
            st.success(f"{stats['pages_count']} / {stats['files_count']}")
        else:
            st.warning("PDF")

    st.divider()
    st.markdown(f"### {t['controls_header']}")
    st.markdown(f"**{t['mode_label']}**")
    for m_choice in MODE_CHOICES:
        is_curr = st.session_state.active_mode == m_choice
        btn_label = f"{'✅ ' if is_curr else ''}{MODE_SHORT_LABELS[m_choice]}"
        if st.button(btn_label, key=f"side_mode_{m_choice}", use_container_width=True):
            st.session_state.active_mode = m_choice
            if st.session_state.vector_store is not None:
                answer, docs = get_answer(
                    st.session_state.vector_store,
                    MODE_AUTO_PROMPTS[m_choice],
                    mode=m_choice,
                    language=response_language,
                    k=st.session_state.topk_slider,
                )
                source_list = [
                    {
                        "source": d.metadata["source"],
                        "page": d.metadata["page"],
                        "snippet": d.page_content,
                    }
                    for d in docs
                ]
                st.session_state.messages.append({"role": "user", "content": MODE_AUTO_PROMPTS[m_choice]})
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": source_list,
                        "query": MODE_AUTO_PROMPTS[m_choice],
                        "mode": m_choice,
                    }
                )
                _record_history(MODE_AUTO_PROMPTS[m_choice], answer, m_choice, response_language)
                st.session_state.current_page = "chat"
            st.rerun()
    st.caption(MODE_DESCRIPTIONS.get(st.session_state.active_mode, ""))

    top_k = st.slider(t["topk_label"], min_value=2, max_value=8, key="topk_slider")

    st.divider()
    if st.button(t["clear_btn"], use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    pdf_report_bytes = _build_session_pdf_bytes(
        lang_val=response_language,
        brief_val=st.session_state.policy_brief,
        msgs_list=st.session_state.messages,
        hist_list=st.session_state.session_history,
        mode_val=st.session_state.active_mode,
        top_k_val=top_k,
        loaded_files=list(st.session_state.pages_by_file.keys()),
    )
    st.download_button(
        label=t["export_btn"],
        data=pdf_report_bytes,
        file_name="insureease_ai_report.pdf",
        mime="application/pdf",
        key="sidebar_pdf_download",
        use_container_width=True,
    )

answer_mode = st.session_state.active_mode
active_page = st.session_state.current_page

# Hero Header
st.markdown(
    f"""
    <div class="hero-box">
        <h2>{t["hero_title"]}</h2>
        <p>{t["hero_sub"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# PAGE 1: DASHBOARD
if active_page == "dashboard":
    # Top Subpage Navigation Cards (single set at top)
    with st.container(border=True):
        p_cols = st.columns(3)
        if p_cols[0].button(t["view_chat"], key="card_open_chat", use_container_width=True):
            st.session_state.current_page = "chat"
            st.rerun()
        if p_cols[1].button(t["view_brief"], key="card_open_brief", use_container_width=True):
            st.session_state.current_page = "brief"
            st.rerun()
        if p_cols[2].button(t["view_explorer"], key="card_open_exp", use_container_width=True):
            st.session_state.current_page = "explorer"
            st.rerun()

    # Larger Square Dialogue Box Cards directly below Subpage Cards
    info_c1, info_c2, info_c3 = st.columns(3)

    loaded_files_list = list(st.session_state.pages_by_file.keys())
    avg_chunks = (
        round(st.session_state.stats["chunks_count"] / max(1, st.session_state.stats["pages_count"]), 1)
        if st.session_state.stats["pages_count"] > 0
        else 0
    )
    readiness_score = 0
    if st.session_state.vector_store is not None:
        readiness_score += 50
    if st.session_state.policy_brief:
        readiness_score += 25
    if len(st.session_state.session_history) > 0 or len(st.session_state.messages) > 0:
        readiness_score += 25

    with info_c1:
        st.markdown(
            f"""
            <div class="square-card">
                <div class="square-card-title">📄 {t["kpi_policies"]} ({st.session_state.stats["files_count"]})</div>
                <div>Pages: <b>{st.session_state.stats["pages_count"]}</b> • Chunks: <b>{st.session_state.stats["chunks_count"]}</b></div>
                <div class="square-card-meta">Avg Chunks/Page: <b>{avg_chunks}</b> • Readiness: <b>{readiness_score}%</b></div>
                <div class="square-card-meta">{", ".join(loaded_files_list) if loaded_files_list else t["brief_empty_sub"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with info_c2:
        st.markdown(
            f"""
            <div class="square-card">
                <div class="square-card-title">{t["controls_header"]}</div>
                <div>Language: <b>{response_language}</b></div>
                <div>Mode: <b>{MODE_SHORT_LABELS[answer_mode]}</b></div>
                <div class="square-card-meta">Top-K Retrieval: <b>{top_k}</b> chunks • FAISS + Groq RAG</div>
                <div class="square-card-meta">{MODE_DESCRIPTIONS.get(answer_mode, "")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with info_c3:
        st.markdown(
            f"""
            <div class="square-card">
                <div class="square-card-title">{t["view_chat"]}</div>
                <div>Saved History: <b>{len(st.session_state.session_history)}</b></div>
                <div>Brief Status: <b>{"Ready" if st.session_state.policy_brief else "Pending"}</b></div>
                <div class="square-card-meta">Indexed Clauses: <b>{st.session_state.stats["chunks_count"]}</b> searchable vectors</div>
                <div class="square-card-meta">Multi-language clause verification active</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Dynamic Feature 1: Policy Index & Session Readiness Meter
    with st.container(border=True):
        st.markdown('<div class="panel-title">📈 Policy Intelligence Readiness</div>', unsafe_allow_html=True)
        st.progress(readiness_score / 100.0)
        st.caption(
            f"Index: {st.session_state.stats['chunks_count']} vectors | Brief: {'Ready' if st.session_state.policy_brief else 'Pending'} | Saved Q&A Turns: {len(st.session_state.session_history)}"
        )

    # Dynamic Feature 2: Interactive Clause Radar Tags
    with st.container(border=True):
        st.markdown('<div class="panel-title">🎯 Clause Radar — Instant Policy Scan</div>', unsafe_allow_html=True)
        radar_cols = st.columns(len(CLAUSE_RADAR_TAGS))
        for idx, (tag_label, tag_prompt) in enumerate(CLAUSE_RADAR_TAGS):
            if radar_cols[idx].button(tag_label, key=f"radar_tag_{idx}", use_container_width=True):
                _trigger_dashboard_query(tag_label, tag_prompt, answer_mode, response_language, top_k, t["brief_empty_sub"])

    # Dynamic Feature 3: Claim Red-Flag & Exclusion Risk Checker + Scenario Check
    with st.container(border=True):
        st.markdown('<div class="panel-title">🛡️ Insurance Scenario & Claim Red-Flag Checker</div>', unsafe_allow_html=True)
        sc_cols = st.columns([2, 1])
        selected_scenario = sc_cols[0].selectbox(
            "Select Insurance Scenario",
            list(INSURANCE_SCENARIOS.keys()),
            key="ins_scenario_select",
            label_visibility="collapsed",
        )
        if sc_cols[1].button("🔍 Check Scenario", key="ins_scenario_run", type="primary", use_container_width=True):
            _trigger_dashboard_query(
                selected_scenario,
                INSURANCE_SCENARIOS[selected_scenario],
                answer_mode,
                response_language,
                top_k,
                t["brief_empty_sub"],
            )

        rf_cols = st.columns([2, 1])
        selected_red_flag = rf_cols[0].selectbox(
            "Select Claim Red-Flag Situation",
            list(RED_FLAG_SITUATIONS.keys()),
            key="red_flag_select",
            label_visibility="collapsed",
        )
        if rf_cols[1].button("🚨 Scan Red Flags", key="red_flag_run", use_container_width=True):
            _trigger_dashboard_query(
                f"Red Flag: {selected_red_flag}",
                RED_FLAG_SITUATIONS[selected_red_flag],
                answer_mode,
                response_language,
                top_k,
                t["brief_empty_sub"],
            )

    # Saved Session & Q&A History on Dashboard
    with st.container(border=True):
        st.markdown(f'<div class="panel-title">{t["history_title"]}</div>', unsafe_allow_html=True)
        if not st.session_state.session_history:
            st.caption(t["history_empty"])
        else:
            for h_idx, h_item in enumerate(reversed(st.session_state.session_history), start=1):
                with st.expander(
                    f"#{h_idx} — {h_item['question'][:90]} ({h_item['language']} • {h_item['mode']})",
                    expanded=False,
                ):
                    st.markdown(f"**Question:** {h_item['question']}")
                    st.markdown(h_item["answer"])

# PAGE 2: POLICY Q&A CHAT
elif active_page == "chat":
    top_chat_cols = st.columns([1, 2])
    if top_chat_cols[0].button(t["back_to_dash"], key="back_to_dash_chat"):
        st.session_state.current_page = "dashboard"
        st.rerun()

    chat_pdf_bytes = _build_session_pdf_bytes(
        lang_val=response_language,
        brief_val=st.session_state.policy_brief,
        msgs_list=st.session_state.messages,
        hist_list=st.session_state.session_history,
        mode_val=st.session_state.active_mode,
        top_k_val=top_k,
        loaded_files=list(st.session_state.pages_by_file.keys()),
    )
    top_chat_cols[1].download_button(
        label=t["export_btn"],
        data=chat_pdf_bytes,
        file_name="insureease_ai_report.pdf",
        mime="application/pdf",
        key="chat_page_pdf_download",
        use_container_width=True,
    )

    with st.container(border=True):
        st.markdown(f'<div class="panel-title">{t["quick_title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel-muted">{t["quick_sub"]}</div>', unsafe_allow_html=True)
        q_cols = st.columns(4)
        quick_prompts = [
            (t["q1_btn"], t["q1_prompt"]),
            (t["q2_btn"], t["q2_prompt"]),
            (t["q3_btn"], t["q3_prompt"]),
            (t["q4_btn"], t["q4_prompt"]),
        ]
        for idx, (label, sample_q) in enumerate(quick_prompts):
            if q_cols[idx].button(label, key=f"quick_btn_{idx}", use_container_width=True):
                st.session_state.pending_question = sample_q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(t["sources_label"]):
                    for src in msg["sources"]:
                        st.markdown(f"**{src['source']} — Page {src['page']}**")
                        st.caption(src["snippet"][:320] + "...")

    typed_prompt = st.chat_input(t["chat_placeholder"])
    user_query = st.session_state.pending_question or typed_prompt
    st.session_state.pending_question = None

    if user_query:
        _run_chat_turn(
            query_text=user_query,
            mode_val=answer_mode,
            lang_val=response_language,
            k_val=top_k,
            sources_title=t["sources_label"],
            empty_err=t["brief_empty_sub"],
        )

# PAGE 3: POLICY SUMMARY & CHECKLIST
elif active_page == "brief":
    if st.button(t["back_to_dash"], key="back_to_dash_brief"):
        st.session_state.current_page = "dashboard"
        st.rerun()

    with st.container(border=True):
        st.markdown(f'<div class="panel-title">{t["brief_title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel-muted">{t["brief_sub"]}</div>', unsafe_allow_html=True)

    if st.session_state.vector_store is None:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{t["brief_empty_title"]}</div>', unsafe_allow_html=True)
            st.caption(t["brief_empty_sub"])
    else:
        if st.button(t["brief_btn"], type="primary"):
            with st.spinner("Groq AI..."):
                brief_text, _ = generate_policy_brief(
                    st.session_state.vector_store,
                    language=response_language,
                )
                st.session_state.policy_brief = brief_text

        with st.container(border=True):
            if st.session_state.policy_brief:
                st.markdown(st.session_state.policy_brief)
            else:
                st.caption(t["brief_hint"])

# PAGE 4: PAGE CLAUSE EXPLORER
elif active_page == "explorer":
    if st.button(t["back_to_dash"], key="back_to_dash_exp"):
        st.session_state.current_page = "dashboard"
        st.rerun()

    with st.container(border=True):
        st.markdown(f'<div class="panel-title">{t["exp_title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="panel-muted">{t["exp_sub"]}</div>', unsafe_allow_html=True)

    if not st.session_state.pages_by_file:
        with st.container(border=True):
            st.markdown(f'<div class="panel-title">{t["exp_empty_title"]}</div>', unsafe_allow_html=True)
            st.caption(t["exp_empty_sub"])
    else:
        with st.container(border=True):
            selected_file = st.selectbox(t["exp_file_lbl"], list(st.session_state.pages_by_file.keys()))
            file_pages = st.session_state.pages_by_file[selected_file]
            available_pages = sorted(file_pages.keys())

            col_p, col_s = st.columns([1, 2])
            selected_page = col_p.selectbox(t["exp_page_lbl"], available_pages)
            keyword = col_s.text_input(t["exp_kw_lbl"], placeholder=t["exp_kw_ph"])

            page_text = file_pages[selected_page]
            if keyword.strip():
                matched_lines = [
                    line for line in page_text.splitlines() if keyword.strip().lower() in line.lower()
                ]
                if matched_lines:
                    st.success(f"{len(matched_lines)} — Page {selected_page}")
                    for ln in matched_lines:
                        st.markdown(f"- {ln}")
                else:
                    st.warning(f"'{keyword}' — Page {selected_page}")

            with st.expander(f"{selected_file} — Page {selected_page}", expanded=False):
                st.text_area("Extracted Page Content", value=page_text, height=260, label_visibility="collapsed")
# End of InsureEase AI app.py
# Duplicate bottom subpage cards removed
# Square dialogue cards preserved below subpage cards
# Insurance Clause & Claim Red-Flag Checker active
# Return button set to Dashboard on subpages
# All 12 languages preserved
# All response modes preserved
# All session states preserved
# Auto language sync on chat & brief enabled
# Saved session history on Dashboard & PDF export on Sidebar + Chat enabled
# Ready for Streamlit execution