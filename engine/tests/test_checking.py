"""How an answer is read and compared."""

from __future__ import annotations

from lobotoroboto_engine.language import checking


def test_an_answer_ends_where_its_phrase_ends() -> None:
    assert checking.first_phrase(" Dar es Salaam, which is located") == "Dar es Salaam"
    assert checking.first_phrase(" Paris.\n\nParis is the capital") == "Paris"
    assert checking.first_phrase(" F. Scott Fitzgerald. He wrote") == "F. Scott Fitzgerald"
    assert checking.first_phrase(' "Dodoma" is') == ""
    assert checking.first_phrase(" Bern") == "Bern"
    assert checking.first_phrase("") == ""


def test_an_answer_counts_as_whole_words_at_the_start() -> None:
    assert checking.begins_with("Dodoma, a city located in", "Dodoma")
    assert checking.begins_with(" dodoma.", " Dodoma ")
    assert checking.begins_with("Dar es Salaam is", "Dar es Salaam")
    assert not checking.begins_with("Dodomas", "Dodoma")
    assert not checking.begins_with("the city of Dodoma", "Dodoma")
    assert not checking.begins_with("Dodoma", "")
    assert checking.plain(" Paris.\n") == "paris"
