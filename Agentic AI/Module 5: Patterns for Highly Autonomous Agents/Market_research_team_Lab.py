"""
Summer Sunglasses Campaign Pipeline

Agents:
1. Market Research Agent
2. Graphic Designer Agent
3. Copywriter Agent
4. Packaging Agent

Project dependencies:
    pip install aisuite openai pillow python-dotenv

This project also expects local modules:
    tools.py
    utils.py

Configure the required API credentials in your environment or .env file.
"""

import base64
import json
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import aisuite
import openai
from dotenv import load_dotenv
from PIL import Image

import tools
import utils


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

load_dotenv()

CHAT_MODEL = "openai:gpt-6-luna"
IMAGE_MODEL = "gpt-image-2.6-flare"
DEFAULT_IMAGE_SIZE = "1024x1024"
DEFAULT_IMAGE_QUALITY = "medium"

client = aisuite.Client()
openai_client = openai.OpenAI()

# Register the tools that the market research agent can use.
tools.tavily_search_tool("trends in sunglasses fashion")
tools.product_catalog_tool()


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def extract_json_object(content: str) -> dict[str, Any]:
    """Extract and parse the first JSON object found in a model response."""
    match = re.search(r"\{.*\}", content, re.DOTALL)

    if not match:
        raise ValueError("The model response did not contain a JSON object.")

    parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("The extracted JSON value must be an object.")

    return parsed


# ---------------------------------------------------------------------
# 1. Market Research Agent
# ---------------------------------------------------------------------

def market_research_agent(return_messages: bool = False):
    """
    Research current sunglasses trends and match them with catalog products.

    Args:
        return_messages: If True, return both the final response and the
            conversation messages.

    Returns:
        The market research summary, optionally paired with conversation
        messages.
    """
    utils.log_agent_title_html("Market Research Agent", "🕵️‍♂️")

    current_date = datetime.now().strftime("%Y-%m-%d")

    prompt = f"""
You are a fashion market research agent tasked with preparing a trend
analysis for a summer sunglasses campaign.

Your goal:
1. Explore current fashion trends related to sunglasses using web search.
2. Review the internal product catalog to identify items that align with
   those trends.
3. Recommend one or more products from the catalog that best match
   emerging trends.
4. Today's date is {current_date}.

You can call the following tools:
- tavily_search_tool: to discover external web trends.
- product_catalog_tool: to inspect the internal sunglasses catalog.

Once your analysis is complete, summarize:
- The top 2–3 trends you found.
- The product(s) from the catalog that fit these trends.
- Why they are a good fit for the summer campaign.
"""

    messages = [{"role": "user", "content": prompt}]
    available_tools = tools.get_available_tools()

    while True:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            reasoning_effort="none",
            messages=messages,
            tools=available_tools,
            tool_choice="auto",
        )

        message = response.choices[0].message

        if message.tool_calls:
            messages.append(message)

            for tool_call in message.tool_calls:
                utils.log_tool_call_html(
                    tool_call.function.name,
                    tool_call.function.arguments,
                )

                result = tools.handle_tool_call(tool_call)
                utils.log_tool_result_html(result)

                messages.append(
                    tools.create_tool_response_message(tool_call, result)
                )

            continue

        if message.content:
            utils.log_final_summary_html(message.content)
            return (
                (message.content, messages)
                if return_messages
                else message.content
            )

        utils.log_unexpected_html()

        error_message = (
            "[⚠️ Unexpected response: no tool calls or content returned]"
        )

        return (
            (error_message, messages)
            if return_messages
            else error_message
        )


# ---------------------------------------------------------------------
# 2. Graphic Designer Agent
# ---------------------------------------------------------------------

def graphic_designer_agent(
    trend_insights: str,
    caption_style: str = "short punchy",
    size: str = DEFAULT_IMAGE_SIZE,
) -> dict[str, str]:
    """
    Generate a campaign image prompt and caption, then create the image.

    Args:
        trend_insights: Market research findings.
        caption_style: Desired style of the marketing caption.
        size: Image dimensions supported by the image-generation API.

    Returns:
        A dictionary containing the image path, image prompt, and caption.
    """
    utils.log_agent_title_html("Graphic Designer Agent", "🎨")

    # Step 1: Generate an image prompt and caption.
    system_message = (
        "You are a visual marketing assistant. Based on the input trend "
        "insights, write a creative and visual prompt for an AI image "
        "generation model, and also a short caption."
    )

    user_prompt = f"""
Trend insights:
{trend_insights}

Please output:
1. A vivid, descriptive prompt to guide image generation.
2. A marketing caption in this style: {caption_style}.

Respond in this JSON format:
{{
    "prompt": "...",
    "caption": "..."
}}
"""

    chat_response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = chat_response.choices[0].message.content

    if not content:
        raise ValueError("The graphic designer model returned an empty response.")

    parsed = extract_json_object(content.strip())
    prompt = parsed.get("prompt")
    caption = parsed.get("caption")

    if not prompt or not caption:
        raise ValueError(
            "The graphic designer response must include 'prompt' and 'caption'."
        )

    # Step 2: Generate the campaign image.
    image_response = openai_client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt,
        size=size,
        quality=DEFAULT_IMAGE_QUALITY,
        n=1,
    )

    image_base64 = image_response.data[0].b64_json

    if not image_base64:
        raise ValueError("The image-generation response did not contain image data.")

    image_bytes = base64.b64decode(image_base64)
    image = Image.open(BytesIO(image_bytes))

    image_path = Path("generated_image.png")
    image.save(image_path)

    utils.log_final_summary_html(
        f"""
        <h3>Generated Image and Caption</h3>
        <p><strong>Image Path:</strong>
        <code>{image_path}</code></p>
        <p><strong>Generated Image:</strong></p>
        <img
            src="{image_path}"
            alt="Generated Image"
            style="
                max-width: 100%;
                height: auto;
                border: 1px solid #ccc;
                border-radius: 8px;
                margin-top: 10px;
                margin-bottom: 10px;
            "
        >
        <p><strong>Prompt:</strong> {prompt}</p>
        <p><strong>Caption:</strong> {caption}</p>
        """
    )

    return {
        "image_path": str(image_path),
        "prompt": prompt,
        "caption": caption,
    }


# ---------------------------------------------------------------------
# 3. Copywriter Agent
# ---------------------------------------------------------------------

def copywriter_agent(
    image_path: str,
    trend_summary: str,
    model: str = CHAT_MODEL,
) -> dict[str, str]:
    """
    Generate a campaign quote based on the generated image and trend summary.

    Args:
        image_path: Path to the local campaign image.
        trend_summary: Text produced by the market research agent.
        model: Chat model identifier accepted by aisuite.

    Returns:
        A dictionary containing the quote, justification, and image path.
    """
    utils.log_agent_title_html("Copywriter Agent", "✍️")

    # Step 1: Load the local image and encode it as Base64.
    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()

    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    # Step 2: Build the multimodal message.
    messages = [
        {
            "role": "system",
            "content": (
                "You are a copywriter who creates elegant campaign quotes "
                "based on an image and a marketing trend summary."
            ),
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_image}",
                        "detail": "auto",
                    },
                },
                {
                    "type": "text",
                    "text": f"""
Here is a visual marketing image and a trend analysis.

Trend summary:
\"\"\"{trend_summary}\"\"\"

Please return a JSON object in this format:
{{
    "quote": "A short, elegant campaign phrase (maximum 12 words)",
    "justification": "Why this quote matches the image and trend"
}}
""",
                },
            ],
        },
    ]

    # Step 3: Send the request through aisuite.
    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("The copywriter model returned an empty response.")

    utils.log_final_summary_html(content)

    # Step 4: Parse the JSON response.
    try:
        parsed = extract_json_object(content.strip())
    except (ValueError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not parse the copywriter response as JSON: {error}"
        ) from error

    quote = parsed.get("quote")
    justification = parsed.get("justification")

    if not quote or not justification:
        raise ValueError(
            "The copywriter response must include 'quote' and 'justification'."
        )

    parsed["image_path"] = image_path
    return parsed


# ---------------------------------------------------------------------
# 4. Packaging Agent
# ---------------------------------------------------------------------

def packaging_agent(
    trend_summary: str,
    image_url: str,
    quote: str,
    justification: str,
    output_path: str = "campaign_summary.md",
) -> str:
    """
    Package campaign assets into a Markdown report for executive review.

    Args:
        trend_summary: Summary of the market trends.
        image_url: Image path or URL to include in the Markdown report.
        quote: Marketing quote to feature in the report.
        justification: Explanation of why the quote fits the campaign.
        output_path: Destination path for the Markdown report.

    Returns:
        Path to the saved Markdown report.
    """
    utils.log_agent_title_html("Packaging Agent", "📦")

    # Step 1: Prepare the campaign image section.
    styled_image_markdown = (
        f"![Generated campaign image]({image_url})"
    )

    # Step 2: Refine the trend summary for an executive audience.
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a marketing communication expert writing "
                    "elegant campaign summaries for executives."
                ),
            },
            {
                "role": "user",
                "content": f"""
Please rewrite the following trend summary to be clear, professional,
and engaging for a CEO audience.

\"\"\"{trend_summary.strip()}\"\"\"
""",
            },
        ],
    )

    beautified_summary = response.choices[0].message.content

    if not beautified_summary:
        raise ValueError("The packaging model returned an empty summary.")

    beautified_summary = beautified_summary.strip()
    utils.log_tool_result_html(beautified_summary)

    # Step 3: Combine all campaign assets into Markdown.
    markdown_content = f"""# 🕶️ Summer Sunglasses Campaign – Executive Summary

## 📊 Refined Trend Insights

{beautified_summary}

## 🎯 Campaign Visual

{styled_image_markdown}

## ✍️ Campaign Quote

{quote.strip()}

## ✅ Why This Works

{justification.strip()}

---

*Report generated on {datetime.now().strftime("%Y-%m-%d")}*
"""

    # Step 4: Save the report.
    report_path = Path(output_path)
    report_path.write_text(markdown_content, encoding="utf-8")

    return str(report_path)


# ---------------------------------------------------------------------
# 5. Complete Campaign Pipeline
# ---------------------------------------------------------------------

def run_sunglasses_campaign_pipeline(
    output_path: str | None = None,
) -> dict[str, Any]:
    """
    Run the complete summer sunglasses campaign pipeline.

    Steps:
        1. Research sunglasses trends and match catalog products.
        2. Generate a campaign visual and caption.
        3. Generate a campaign quote based on the image and trends.
        4. Create an executive Markdown report.

    Args:
        output_path: Optional destination path for the final report.
            A timestamped filename is generated when omitted.

    Returns:
        A dictionary containing all intermediate results and the
        final Markdown report path.
    """
    # 1. Market research.
    trend_summary = market_research_agent()
    print("✅ Market research completed.")

    # 2. Generate the campaign image and caption.
    visual_result = graphic_designer_agent(
        trend_insights=trend_summary,
    )
    print("🖼️ Campaign image generated.")

    # 3. Generate a quote based on the image and trends.
    quote_result = copywriter_agent(
        image_path=visual_result["image_path"],
        trend_summary=trend_summary,
    )
    print("💬 Campaign quote created.")

    # 4. Generate the executive Markdown report.
    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = f"campaign_summary_{timestamp}.md"

    markdown_path = packaging_agent(
        trend_summary=trend_summary,
        image_url=visual_result["image_path"],
        quote=quote_result["quote"],
        justification=quote_result["justification"],
        output_path=output_path,
    )
    print(f"📦 Campaign report generated: {markdown_path}")

    return {
        "trend_summary": trend_summary,
        "visual": visual_result,
        "quote": quote_result,
        "markdown_path": markdown_path,
    }


# ---------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------

if __name__ == "__main__":
    results = run_sunglasses_campaign_pipeline()
    print("\nCampaign pipeline completed successfully.")
    print(f"Final report: {results['markdown_path']}")
    print(f"Generated image: {results['visual']['image_path']}")
