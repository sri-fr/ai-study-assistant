import random

def generate_questions(chunks, num_questions=6):
    questions = {
        "2_mark": [],
        "5_mark": [],
        "long": []
    }

    for chunk in chunks:
        sentences = chunk.split(".")
        sentences = [s.strip() for s in sentences if len(s.strip()) > 30]

        for s in sentences:
            if len(questions["2_mark"]) < 2:
                questions["2_mark"].append(
                    "Define: " + s.split(" is ")[0] + "."
                )
            elif len(questions["5_mark"]) < 2:
                questions["5_mark"].append(
                    "Explain: " + s.split(" is ")[0] + "."
                )
            elif len(questions["long"]) < 2:
                questions["long"].append(
                    "Discuss in detail: " + s.split(" is ")[0] + "."
                )

        if all(len(v) >= 2 for v in questions.values()):
            break

    return questions
