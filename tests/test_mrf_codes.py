"""The priced-code list: normalisation, professional lines, candidate fields."""

import pandas as pd

from pt_healthcare import mrf_codes


def test_normalize_keeps_base_codes_and_drops_modifiers_and_junk():
    assert [mrf_codes.normalize(raw) for raw in (
        "45378", " 45378-PT ", "93306-26", "P9017BL", "0001A", "0791T",
        "1109900001", "(BLANK)", "W9049", "",
    )] == ["45378", "45378", "93306", "P9017", "0001A", "0791T", "", "", "", ""]


def test_from_frame_counts_hospitals_and_keeps_the_mrf_description():
    frame = pd.DataFrame({
        "CPT": ["80053", "80053", "80054", "93306-26", "93306", None],
        "HCPCS": [None, None, None, None, None, "G0206"],
        "hospital_name": ["A", "B", "A", "A", "B", "A"],
        "description": ["COMPREHENSIVE METABOLIC PANEL", "COMPREHENSIVE METABOLIC PANEL",
                        "IOMPONENT CANNOT INACTIVATE", "ECHO TTE", "ECHO TTE", "MAMMO DX"],
    })

    codes = mrf_codes.from_frame(frame)

    assert codes["80053"] == {"n_hospitals": 2, "mrf_description": "COMPREHENSIVE METABOLIC PANEL",
                              "has_professional": False}
    assert codes["80054"]["mrf_description"] == "IOMPONENT CANNOT INACTIVATE"
    assert codes["93306"]["has_professional"] is True, "modifier 26 is a professional line"
    assert codes["G0206"]["n_hospitals"] == 1


def test_professional_needs_fee_wording_not_the_word_professional():
    frame = pd.DataFrame({
        "CPT": ["36415", "99999"],
        "hospital_name": ["A", "A"],
        "description": ["VENIPUNCTURE, NECESSITATING THE SKILL OF A PHYSICIAN OR OTHER "
                        "QUALIFIED HEALTH CARE PROFESSIONAL", "PRO FEE LEVEL 3"],
    })

    codes = mrf_codes.from_frame(frame)

    assert codes["36415"]["has_professional"] is False
    assert codes["99999"]["has_professional"] is True


def test_candidate_fields_carry_the_price_file_context():
    assert mrf_codes.candidate_fields(
        {"n_hospitals": 28, "mrf_description": "COMPREHENSIVE METABOLIC PANEL",
         "has_professional": False}
    ) == {"hospitals": 28, "billed_as": "COMPREHENSIVE METABOLIC PANEL"}
    assert mrf_codes.candidate_fields(
        {"n_hospitals": 29, "mrf_description": "ACUITY LEVEL 3", "has_professional": True}
    )["professional_fee"] is True


def test_the_sql_and_the_frame_agree(tmp_path):
    import duckdb

    con = duckdb.connect(str(tmp_path / "t.duckdb"))
    con.execute("CREATE TABLE rows_ext (row_id VARCHAR, hospital VARCHAR, description VARCHAR,"
                " cpt VARCHAR, hcpcs VARCHAR, rate DOUBLE)")
    con.execute("INSERT INTO rows_ext VALUES "
                "('1','A','COMPREHENSIVE METABOLIC PANEL','80053',NULL,10),"
                "('2','B','COMPREHENSIVE METABOLIC PANEL','80053',NULL,11),"
                "('3','A','ECHO TTE','93306-26',NULL,50),"
                "('4','A','MAMMO DX',NULL,'G0206',90),"
                "('5','A','NO RATE','27490',NULL,NULL),"
                "('6','A','CHARGE','1109900001',NULL,5)")
    rows = {code: (family, n, description, professional) for code, family, n, _, description, _, professional
            in con.execute(mrf_codes.MRF_CODES_SQL).fetchall()}

    assert set(rows) == {"80053", "93306", "G0206"}, "unpriced and non-code lines are dropped"
    assert rows["80053"] == ("CPT", 2, "COMPREHENSIVE METABOLIC PANEL", False)
    assert rows["93306"][3] is True
    assert rows["G0206"][0] == "HCPCS"


def test_merge_marks_agreement_keeps_unpriced_real_codes_and_drops_made_up_ones():
    priced = {
        "29882": {"n_hospitals": 15, "mrf_description": "ARTHRO KNEE MENISCUS REPAIR",
                  "has_professional": False},
        "29881": {"n_hospitals": 20, "mrf_description": "ARTHRO KNEE MENISCECTOMY",
                  "has_professional": False},
    }
    searched = [{"code": "29882", "text": "Arthroscopy, knee, surgical; meniscus repair",
                 "score": 4.4}]

    merged = mrf_codes.merge_candidates(
        searched, ["29882", "29881", "27490", "99999"], priced,
        {"29881": "Arthroscopy, knee, surgical; meniscectomy",
         "27490": "Arthroscopy, knee, for meniscus repair"})

    assert [item["code"] for item in merged] == ["27490", "29881", "29882"], "code order"
    by_code = {item["code"]: item for item in merged}
    assert by_code["29882"]["source"] == "search+model"
    assert by_code["29881"]["source"] == "model"
    assert by_code["29881"]["billed_as"] == "ARTHRO KNEE MENISCECTOMY"
    assert by_code["27490"]["hospitals"] == 0, "real but unpriced stays visible"
    assert "99999" not in by_code, "not in the index: made up"


def test_quoted_descriptor_codes_takes_the_longest_priced_quote():
    from pt_healthcare.mrf_codes import descriptor_index, quoted_descriptor_codes

    catalog = {"CPT": {"27486": "Revision or replacement, knee joint",
                       "27487": "Revision or replacement, knee joint, all components",
                       "97002": "Physical therapy re-evaluation"}}
    index = descriptor_index(catalog)
    priced = {"27486": {}, "27487": {}}
    question = "Upmc East is billing revision or replacement, knee joint to Highmark. Price?"
    assert quoted_descriptor_codes(question, index, priced) == {"27486": "revision or replacement knee joint"}
    longer = "What is revision or replacement, knee joint, all components at Upmc East?"
    assert list(quoted_descriptor_codes(longer, index, priced)) == ["27487"]
    # an unpriced code is never named this way
    assert quoted_descriptor_codes("a physical therapy re-evaluation", index, priced) == {}


def test_drop_guidance_keeps_the_procedure():
    from pt_healthcare.mrf_codes import drop_guidance

    text = {"43238": "Upper gastrointestinal endoscopy; with endoscopic ultrasound guided fine needle aspiration",
            "76942": "Ultrasound guidance for biopsy (e.g., core needle, fine needle aspiration)"}
    describe = lambda codes: {code: text.get(code, "") for code in codes}
    assert drop_guidance(["43238", "76942"], describe) == ["43238"]
    assert drop_guidance(["76942"], describe) == ["76942"]
