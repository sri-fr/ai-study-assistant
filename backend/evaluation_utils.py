from sentence_transformers import util
import random

MOTIVATION_QUOTES = [
    "Progress over perfection. Keep going.",
    "Every attempt makes you better.",
    "Clarity comes with practice.",
    "Your effort matters more than accuracy.",
    "Learning happens when you try."
]

def evaluate_answer(student_answer, reference_answer, model):
    student_emb = model.encode(student_answer)
    ref_emb = model.encode(reference_answer)

    similarity = util.cos_sim(student_emb, ref_emb).item()

    feedback = []

    if similarity > 0.75:
        feedback.append("✅ Strong conceptual understanding.")
    elif similarity > 0.45:
        feedback.append("⚠️ Partial understanding. Improve explanation.")
    else:
        feedback.append("❌ Weak relevance to the topic. Revise the concept.")

    if len(student_answer.split()) < 10:
        feedback.append("✍️ Try elaborating your answer.")

    if "." not in student_answer:
        feedback.append("📝 Improve grammar and sentence structure.")

    return {
        "similarity_score": round(similarity, 2),
        "feedback": feedback,
        "motivation": random.choice(MOTIVATION_QUOTES)
    }
