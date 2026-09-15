"""Exceptions rendered as OpenAI-style error bodies."""


class ApiError(Exception):
    def __init__(self, message, status=400, type="invalid_request_error", param=None, code=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.type = type
        self.param = param
        self.code = code

    def to_body(self):
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


class ModelNotFound(ApiError):
    def __init__(self, name):
        super().__init__(f"The model '{name}' does not exist", status=404, param="model", code="model_not_found")
