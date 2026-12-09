// Excerpt of llama.cpp tests/test-chat.cpp at commit c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06
// (PR #33626 "add qwen4"), MIT License, Copyright (c) 2023-2026 The ggml authors, see ../LICENSE.
// Reference only: this excerpt does not compile on its own. Between the marker lines the text is
// verbatim; the marker lines give the upstream line range of each block.
//
// Part 1, the Qwen4 blocks that the PR added (upstream line ranges; the diff adds each block plus one blank line):
//    2906-2975   test_template_output_peg_parsers(): the Qwen4 PEG parser cases
//    8713-8718   test_template_generation_prompt(): the Qwen4 generation prompts
//    9678-9741   test_qwen4_chat_session()
//    9893-9893   test_reasoning_effort_caps(): the Qwen4 effort levels
//   10078-10078  main(): the call of test_qwen4_chat_session()
// Part 2, the fixtures those blocks use (unchanged by the PR):
//     507-539    special_function_tool, special_function_tool_with_optional_param
//    1038-1047   message_user
//    1066-1079   simple_assist_msg()
//    1117-1117   message_assist
//    1130-1130   message_assist_thoughts
//    1143-1144   message_assist_call_thoughts
//    1164-1165   message_assist_prefill_content, message_assist_prefill_reasoning
//    2419-2425   test_template_output_peg_parsers(): invoice_schema
//    2431-2436   test_template_output_peg_parsers(): qwen3_coder_specials
//    8654-8711   test_template_generation_prompt(): system_msg and the helpers basic(), continuation_content(), continuation_reasoning(), check()
//    9879-9882   test_reasoning_effort_caps(): the assert_effort_levels helper
// Not copied: the peg_tester class (upstream lines 1595 on) and the assert/read_templates helpers.

// ====================================================================================================
// Part 1: the Qwen4 blocks
// ====================================================================================================

// ---- tests/test-chat.cpp lines 2906-2975: test_template_output_peg_parsers(): the Qwen4 PEG parser cases ----
    {
        // Qwen4: Qwen3-Coder tool calls, compact "<think>...</think>" with no separators
        auto tst = peg_tester("models/templates/Qwen4-35B-A3B.jinja", detailed_debug);
        tst.specials(qwen3_coder_specials);

        tst.test("I'm\nthinking</think>Hello, world!\nWhat's up?")
            .reasoning_format(COMMON_REASONING_FORMAT_AUTO)
            .enable_thinking(true)
            .expect(message_assist_thoughts)
            .run();

        tst.test("I'm\nthinking</think>Hello, world!\nWhat's up?")
            .enable_thinking(true)
            .reasoning_format(COMMON_REASONING_FORMAT_NONE)
            .expect_content("<think>I'm\nthinking</think>Hello, world!\nWhat's up?")
            .run();

        tst.test("Hello, world!\nWhat's up?")
            .enable_thinking(false)
            .reasoning_format(COMMON_REASONING_FORMAT_AUTO)
            .expect(message_assist)
            .run();

        tst.test(
               "I'm\nthinking</think>"
               "<tool_call>\n"
               "<function=special_function>\n"
               "<parameter=arg1>\n1\n</parameter>\n"
               "</function>\n"
               "</tool_call>")
            .reasoning_format(COMMON_REASONING_FORMAT_AUTO)
            .enable_thinking(true)
            .tools({ special_function_tool })
            .expect(message_assist_call_thoughts)
            .run();

        tst.test(
               "<tool_call>\n"
               "<function=special_function>\n"
               "<parameter=arg1>\n1\n</parameter>\n"
               "</function>\n"
               "</tool_call>"
               "<tool_call>\n"
               "<function=special_function_with_opt>\n"
               "<parameter=arg1>\n1\n</parameter>\n"
               "<parameter=arg2>\n2\n</parameter>\n"
               "</function>\n"
               "</tool_call>")
            .enable_thinking(false)
            .reasoning_format(COMMON_REASONING_FORMAT_AUTO)
            .parallel_tool_calls(true)
            .tools({
                special_function_tool, special_function_tool_with_optional_param
        })
            .expect_tool_calls({
                { "special_function", R"({"arg1": 1})", {} },
                { "special_function_with_opt", R"({"arg1": 1, "arg2": 2})", {} },
            })
            .run();

        tst.test(
               "I need to output the invoice details in JSON</think>"
               R"({"amount": 123.45, "date": "2025-12-03"})")
            .reasoning_format(COMMON_REASONING_FORMAT_AUTO)
            .enable_thinking(true)
            .json_schema(invoice_schema)
            .expect_reasoning("I need to output the invoice details in JSON")
            .expect_content(R"({"amount": 123.45, "date": "2025-12-03"})")
            .run();
    }
// ---- end of lines 2906-2975 ----

// ---- tests/test-chat.cpp lines 8713-8718: test_template_generation_prompt(): the Qwen4 generation prompts ----
    {
        auto tmpls = read_templates("models/templates/Qwen4-35B-A3B.jinja");
        check(tmpls, basic(),                  "<|im_start|>assistant\n<think>");
        check(tmpls, continuation_content(),   "<|im_start|>assistant\n<think>I'm thinking</think>Hello, ");
        check(tmpls, continuation_reasoning(), "<|im_start|>assistant\n<think>I'm");
    }
// ---- end of lines 8713-8718 ----

// ---- tests/test-chat.cpp lines 9678-9741: test_qwen4_chat_session() ----
// Qwen4 writes "<think>" + reasoning + "</think>" + content with no separators
static void test_qwen4_chat_session() {
    LOG_DBG("%s\n", __func__);
    auto tmpls = read_templates("models/templates/Qwen4-35B-A3B.jinja");

    common_chat_templates_inputs inputs;
    inputs.messages         = { message_user };
    inputs.tools            = { special_function_tool };
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;

    {
        common_chat_session session(tmpls.get(), nullptr, inputs);
        assert_equals(std::string("<|im_start|>assistant\n<think>"), session.generation_prompt());
        // the reasoning budget closes with the bare tag, the template never writes a newline before it
        assert_equals(json(std::vector<std::string>{ "</think>", "<tool_call>" }).dump(), json(session.thinking_end_tags()).dump());

        const std::string output =
            "I'm\nthinking</think>"
            "Let me check."
            "<tool_call>\n"
            "<function=special_function>\n"
            "<parameter=arg1>\n1\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        for (size_t i = 0; i < output.size(); i += 3) {
            session.feed(common_chat_input(output.substr(i, 3)));
        }
        assert_msg_equals(simple_assist_msg("Let me check.", "I'm\nthinking", "special_function", "{\"arg1\":1}"), session.finish());
    }

    // thinking off renders an empty think block, the output is content only
    {
        common_chat_templates_inputs off = inputs;
        off.enable_thinking = false;
        common_chat_session session(tmpls.get(), nullptr, off);
        assert_equals(std::string("<|im_start|>assistant\n<think></think>"), session.generation_prompt());
        session.feed(common_chat_input("Hello, world!"));
        assert_msg_equals(simple_assist_msg("Hello, world!"), session.finish());
    }

    // a continued message is written back the way the template renders it
    {
        common_chat_templates_inputs cont;
        cont.messages               = { message_user, message_assist_prefill_content };
        cont.add_generation_prompt  = false;
        cont.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
        cont.reasoning_format       = COMMON_REASONING_FORMAT_AUTO;

        common_chat_session session(tmpls.get(), nullptr, cont);
        assert_equals(std::string("<|im_start|>assistant\n<think>I'm thinking</think>Hello, "), session.generation_prompt());
        session.feed(common_chat_input("world!"));
        assert_msg_equals(simple_assist_msg("Hello, world!", "I'm thinking"), session.msg());
    }

    // tool results are their own turn, "<|im_start|>tool"
    {
        bool found = false;
        common_chat_session session(tmpls.get(), nullptr, inputs);
        for (const auto & d : session.message_delimiters().delimiters) {
            found |= d.role == COMMON_CHAT_ROLE_TOOL && d.delimiter == "<|im_start|>tool\n";
        }
        assert_equals(true, found);
    }
}
// ---- end of lines 9678-9741 ----

// ---- tests/test-chat.cpp lines 9893-9893: test_reasoning_effort_caps(): the Qwen4 effort levels ----
    assert_effort_levels("models/templates/Qwen4-35B-A3B.jinja", { "low", "high", "xhigh" });
// ---- end of lines 9893-9893 ----

// ---- tests/test-chat.cpp lines 10078-10078: main(): the call of test_qwen4_chat_session() ----
        test_qwen4_chat_session();
// ---- end of lines 10078-10078 ----

// ====================================================================================================
// Part 2: the fixtures they use
// ====================================================================================================

// ---- tests/test-chat.cpp lines 507-539: special_function_tool, special_function_tool_with_optional_param ----
static common_chat_tool special_function_tool{
    /* .name = */ "special_function",
    /* .description = */ "I'm special",
    /* .parameters = */ R"({
        "type": "object",
        "properties": {
            "arg1": {
                "type": "integer",
                "description": "The arg."
            }
        },
        "required": ["arg1"]
    })",
};
static common_chat_tool special_function_tool_with_optional_param{
    /* .name = */ "special_function_with_opt",
    /* .description = */ "I'm special but have optional stuff",
    /* .parameters = */ R"({
        "type": "object",
        "properties": {
            "arg1": {
                "type": "integer",
                "description": "The arg."
            },
            "arg2": {
                "type": "integer",
                "description": "The optional arg."
            }
        },
        "required": ["arg1"]
    })",
};

// ---- end of lines 507-539 ----

// ---- tests/test-chat.cpp lines 1038-1047: message_user ----
const common_chat_msg message_user{
    "user",
    "Hey there!",
    /* .content_parts = */ {},
    /* .tool_calls = */ {},
    /* .reasoning_content = */ "",
    /* .tool_name = */ "",
    /* .tool_call_id = */ "",
    /* .extra_json = */ "",
};
// ---- end of lines 1038-1047 ----

// ---- tests/test-chat.cpp lines 1066-1079: simple_assist_msg() ----
static common_chat_msg simple_assist_msg(const std::string & content,
                                         const std::string & reasoning_content = "",
                                         const std::string & tool_name         = "",
                                         const std::string & arguments         = "",
                                         const std::string & id                = "") {
    common_chat_msg msg;
    msg.role              = "assistant";
    msg.content           = content;
    msg.reasoning_content = reasoning_content;
    if (!tool_name.empty() || !id.empty()) {
        msg.tool_calls.push_back({ tool_name, arguments, id });
    }
    return msg;
}
// ---- end of lines 1066-1079 ----

// ---- tests/test-chat.cpp lines 1117-1117: message_assist ----
const common_chat_msg message_assist       = simple_assist_msg("Hello, world!\nWhat's up?");
// ---- end of lines 1117-1117 ----

// ---- tests/test-chat.cpp lines 1130-1130: message_assist_thoughts ----
const common_chat_msg message_assist_thoughts = simple_assist_msg("Hello, world!\nWhat's up?", "I'm\nthinking");
// ---- end of lines 1130-1130 ----

// ---- tests/test-chat.cpp lines 1143-1144: message_assist_call_thoughts ----
const common_chat_msg message_assist_call_thoughts =
    simple_assist_msg("", "I'm\nthinking", "special_function", "{\"arg1\":1}");
// ---- end of lines 1143-1144 ----

// ---- tests/test-chat.cpp lines 1164-1165: message_assist_prefill_content, message_assist_prefill_reasoning ----
const common_chat_msg message_assist_prefill_content   = simple_assist_msg("Hello, ", "I'm thinking");
const common_chat_msg message_assist_prefill_reasoning = simple_assist_msg("", "I'm");
// ---- end of lines 1164-1165 ----

// ---- tests/test-chat.cpp lines 2419-2425: test_template_output_peg_parsers(): invoice_schema ----
    const char * invoice_schema = R"({
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "date": {"type": "string"}
        }
    })";
// ---- end of lines 2419-2425 ----

// ---- tests/test-chat.cpp lines 2431-2436: test_template_output_peg_parsers(): qwen3_coder_specials ----
    // Special tokens of the templates that use the Qwen3-Coder format.
    // Check that the vocab of a model defines them before reuse. A model can share the syntax without the tokens.
    const std::vector<std::string> qwen3_coder_specials = {
        "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    };
// ---- end of lines 2431-2436 ----

// ---- tests/test-chat.cpp lines 8654-8711: test_template_generation_prompt(): system_msg and the helpers basic(), continuation_content(), continuation_reasoning(), check() ----
static void test_template_generation_prompt() {
    common_chat_msg system_msg;
    system_msg.role = "system";
    system_msg.content ="You are a helpful assistant.";

    common_chat_msg tool_call_msg = simple_assist_msg("", "", "special_function", "{\"arg1\": 1}");

    common_chat_msg tool_msg;
    tool_msg.role = "tool";
    tool_msg.tool_name = "special_function";
    tool_msg.tool_call_id = "call0";
    tool_msg.content = "Sunny";

    struct test_case_options {
        std::vector<common_chat_msg> messages;
        bool                         add_generation_prompt  = true;
        common_chat_continuation     continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
        bool                         enable_thinking        = true;
    };

    auto basic = [&]() {
        test_case_options opts;
        opts.messages = { system_msg, message_user };
        return opts;
    };

    auto continuation_content = [&]() {
        test_case_options opts;
        opts.messages               = { system_msg, message_user, message_assist_prefill_content };
        opts.add_generation_prompt  = false;
        opts.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
        return opts;
    };

    auto continuation_reasoning = [&]() {
        test_case_options opts;
        opts.messages               = { system_msg, message_user, message_assist_prefill_reasoning };
        opts.add_generation_prompt  = false;
        opts.continue_final_message = COMMON_CHAT_CONTINUATION_REASONING;
        return opts;
    };

    auto check = [&](const common_chat_templates_ptr & tmpls,
                     const test_case_options & opts,
                     const std::string & expected_generation_prompt) {
        common_chat_templates_inputs inputs;
        inputs.messages               = opts.messages;
        inputs.add_generation_prompt  = opts.add_generation_prompt;
        inputs.continue_final_message = opts.continue_final_message;
        inputs.enable_thinking        = opts.enable_thinking;

        auto params = common_chat_templates_apply(tmpls.get(), inputs);

        assert_contains(params.prompt.str(), system_msg.content);
        assert_contains(params.prompt.str(), message_user.content);
        assert_equals(expected_generation_prompt, params.generation_prompt);
        assert_ends_with(params.prompt.str(), expected_generation_prompt);
    };
// ---- end of lines 8654-8711 ----

// ---- tests/test-chat.cpp lines 9879-9882: test_reasoning_effort_caps(): the assert_effort_levels helper ----
    auto assert_effort_levels = [](const std::string & path, const std::vector<std::string> & expected) {
        auto tmpls = read_templates(path);
        assert_equals(json(expected).dump(), common_chat_templates_get_caps(tmpls.get()).at("reasoning_effort_levels").dump());
    };
// ---- end of lines 9879-9882 ----
