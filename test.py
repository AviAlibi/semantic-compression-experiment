def format_name(firstname, middle_name, lastname, order):
    """
    Formats a name according to the specified order (l-f-m, f-m-l, f-l).

    Parameters:
    - firstname (str): The first name of the person.
    - middle_name (str): The middle name of the person.
    - lastname (str): The last name of the person.
    - order (str): The order of the name, e.g., "l-f-m" for last-first-middle, or "f-m-l" for first-middle-last.

    Returns:
    - str: The formatted name.

    Example:
    format_name("Alice", "Smith", "Johnson", "l-f-m") ➞ "Johnson Smith Alice"
    """
    formatted_name = ""
    if order == "l-f-m":
        formatted_name = f"{lastname}, {firstname} {middle_name}"
    elif order == "f-m-l":
        formatted_name = f"{firstname} {middle_name} {lastname}"
    elif order == "f-l":
        formatted_name = f"{firstname} {lastname}"
    return formatted_name

if __name__ == "__main__":
    firstname = input("Enter first name: ")
    middle_name = input("Enter middle name: ")
    lastname = input("Enter last name: ")
    order = input("Enter order (l-f-m, f-m-l, f-l): ")
    formatted_name = format_name(firstname, middle_name, lastname, order)
    print(f"Formatted name: {formatted_name}")