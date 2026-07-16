from pathlib import Path

from legal_rag.evaluation import (
    ApiChatHttpOutcome,
    chat_evaluation_case_from_dict,
    evaluate_api_chat_turn,
    load_api_chat_evaluation_cases,
)


def build_scenario_payload() -> dict:
    return {
        "scenario_id": "chat_test",
        "description": "测试",
        "turns": [
            {
                "turn_id": "t1",
                "query": "劳动合同试用期最长多久",
                "expected_status": "answered",
                "expected_route_type": "current_core",
                "expected_used_history": False,
                "expected_standalone_query": "劳动合同试用期最长多久",
                "expected_answer_terms": ["六个月"],
            },
            {
                "turn_id": "t2",
                "query": "那不满三个月呢？",
                "expected_status": "answered",
                "expected_route_type": "current_core",
                "expected_used_history": True,
                "expected_standalone_query": "劳动合同期限不满三个月可以约定试用期吗",
                "expected_answer_terms": ["不得约定试用期"],
            },
        ],
    }


def test_chat_evaluation_case_from_dict() -> None:
    case = chat_evaluation_case_from_dict(build_scenario_payload())

    assert case.scenario_id == "chat_test"
    assert len(case.turns) == 2
    assert case.turns[1].expected_used_history is True


def test_evaluate_api_chat_turn_passed() -> None:
    case = chat_evaluation_case_from_dict(build_scenario_payload()).turns[1]

    outcome = ApiChatHttpOutcome(
        status_code=200,
        body={
            "conversation_id": "conv_test",
            "turn_id": "turn_test",
            "standalone_query": "劳动合同期限不满三个月可以约定试用期吗",
            "conversation_rewrite": {
                "used_history": True,
            },
            "query_route": {
                "route_type": "current_core",
            },
            "status": "answered",
            "final_answer": "结论：劳动合同期限不满三个月的，不得约定试用期。[C1]",
        },
    )

    result = evaluate_api_chat_turn(
        case=case,
        outcome=outcome,
    )

    assert result.passed is True
    assert result.checks["used_history_matches"] is True
    assert result.checks["answer_terms_present"] is True


def test_load_api_chat_evaluation_cases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chat_cases.jsonl"
    path.write_text(
        (
            '{"scenario_id":"chat_test","description":"测试","turns":['
            '{"turn_id":"t1","query":"劳动合同试用期最长多久",'
            '"expected_status":"answered",'
            '"expected_route_type":"current_core",'
            '"expected_used_history":false,'
            '"expected_standalone_query":"劳动合同试用期最长多久",'
            '"expected_answer_terms":["六个月"]}'
            "]}"
        ),
        encoding="utf-8",
    )

    cases = load_api_chat_evaluation_cases(path)

    assert len(cases) == 1
    assert cases[0].scenario_id == "chat_test"
