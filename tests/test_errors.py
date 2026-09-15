from app.errors import ApiError, ModelNotFound


def test_api_error_body():
    err = ApiError("bad size", param="size", code="invalid_size")
    assert err.status == 400
    assert err.to_body() == {
        "error": {"message": "bad size", "type": "invalid_request_error", "param": "size", "code": "invalid_size"}
    }


def test_model_not_found_is_404():
    err = ModelNotFound("nope")
    assert err.status == 404
    body = err.to_body()["error"]
    assert body["code"] == "model_not_found" and body["param"] == "model" and "nope" in body["message"]
