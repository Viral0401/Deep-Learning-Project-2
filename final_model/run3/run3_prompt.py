"""Unchanged prompt from the 0.99444 public-score notebook."""
def worked_messages(expression):
    return [{
        "role": "user",
        "content": (
            f"Calculate {expression}. Evaluate parentheses first, then "
            "multiplication, then addition and subtraction. Write short equations "
            "for the intermediate results. For multiplication by a two-digit "
            "number, split that number into tens and ones, compute the two "
            "partial products, and add them. End with a separate line in the "
            "format FINAL: followed by the integer answer."
        ),
    }]
