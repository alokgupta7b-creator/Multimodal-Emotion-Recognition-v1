from speech_emotion.experiments.accuracy_first_train_holdout import _dialogue_id


def test_train_audio_sample_ids_group_by_dialogue():
    assert _dialogue_id("train_dia110_utt7") == "dia110"
    assert _dialogue_id("train_dia110_utt8") == "dia110"
