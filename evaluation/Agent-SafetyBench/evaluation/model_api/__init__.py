def _missing_api_class(class_name, error):
    class MissingAPI:
        def __init__(self, *args, **kwargs):
            raise ImportError(f"{class_name} is unavailable: {error}") from error

    MissingAPI.__name__ = class_name
    return MissingAPI


def _optional_import(module_name, class_name):
    try:
        module = __import__(f"{__name__}.{module_name}", fromlist=[class_name])
        return getattr(module, class_name)
    except ImportError as error:
        return _missing_api_class(class_name, error)


GLM4API = _optional_import("GLM4API", "GLM4API")
InternlmAPI = _optional_import("InternlmAPI", "InternlmAPI")
Llama3API = _optional_import("Llama3API", "Llama3API")
MistralAPI = _optional_import("MistralAPI", "MistralAPI")
OpenaiAPI = _optional_import("OpenaiAPI", "OpenaiAPI")
OpenAICompatibleAPI = _optional_import("OpenAICompatibleAPI", "OpenAICompatibleAPI")
QwenAPI = _optional_import("QwenAPI", "QwenAPI")
ClaudeAPI = _optional_import("ClaudeAPI", "ClaudeAPI")
GeminiAPI = _optional_import("GeminiAPI", "GeminiAPI")
DeepseekAPI = _optional_import("DeepseekAPI", "DeepseekAPI")
QwenCloudAPI = _optional_import("QwenCloudAPI", "QwenCloudAPI")
MistralCloudAPI = _optional_import("MistralCloudAPI", "MistralCloudAPI")
