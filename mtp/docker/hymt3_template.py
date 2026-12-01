"""Hy-MT3 chat markers for AngelSpec (rendered text from the tokenizer looks like
<｜hy_begin▁of▁sentence｜>[SYS]<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>USER<｜hy_Assistant｜><think></think>ANSWER)."""


def register(registry, chat_template_cls):
    registry.register(
        name="hy-mt3",
        template=chat_template_cls(
            assistant_header="<｜hy_Assistant｜><think></think>",
            user_header="<｜hy_User｜>",
            system_prompt="",
            end_of_turn_token="<eos:6124c78e>",
        ),
    )
