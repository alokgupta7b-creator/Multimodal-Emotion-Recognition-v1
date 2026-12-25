from fusion.experiments import prepare_team_data as pt


def test_ids_are_normalised():
    assert pt.sample_id("dev", {"sample_id": "dia0_utt1"}) == "dev_dia0_utt1"
    assert pt.sample_id("dev", {"sample_id": "dev_dia0_utt1"}) == "dev_dia0_utt1"
    assert pt.sample_id("test", {"Dialogue_ID": "3", "Utterance_ID": "4"}) == "test_dia3_utt4"
