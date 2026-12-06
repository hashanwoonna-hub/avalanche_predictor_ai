import csv
import io
import json
import os
import time
import joblib, pandas as pd, plotly.graph_objects as go, streamlit as st
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

st.set_page_config(page_title='Avalanche Predictor', page_icon='🏔️', layout='wide', initial_sidebar_state='collapsed')

class WeatherFetchError(Exception):
    pass


def zoom_to_live_station():
    st.session_state.live_world_view = False


def sync_predictor_control(source_key, target_key):
    st.session_state[target_key] = st.session_state[source_key]


def predictor_widget_keys(is_f, is_in, is_mph):
    temp_unit = 'f' if is_f else 'c'
    snow_unit = 'in' if is_in else 'cm'
    wind_unit = 'mph' if is_mph else 'kmh'
    return {
        'slope': ('predictor_slope_input', 'predictor_slope_slider'),
        'temp': (f'predictor_temp_input_{temp_unit}', f'predictor_temp_slider_{temp_unit}'),
        'snow': (f'predictor_snow_input_{snow_unit}', f'predictor_snow_slider_{snow_unit}'),
        'wind': (f'predictor_wind_input_{wind_unit}', f'predictor_wind_slider_{wind_unit}'),
        'depth': (f'predictor_depth_input_{snow_unit}', f'predictor_depth_slider_{snow_unit}'),
    }


def get_streamlit_secret(name):
    try:
        value = st.secrets.get(name, '')
    except st.errors.StreamlitSecretNotFoundError:
        return ''
    return value.strip() if isinstance(value, str) else ''


def get_gemini_api_key():
    api_key = get_streamlit_secret('GEMINI_API_KEY')
    if api_key:
        return api_key
    try:
        with open('gemini_key.txt', encoding='utf-8') as key_file:
            api_key = key_file.read().strip()
    except FileNotFoundError:
        api_key = ''
    return api_key or os.getenv('GEMINI_API_KEY', '').strip()


def get_openweather_api_key():
    api_key = get_streamlit_secret('OPENWEATHER_API_KEY')
    if api_key:
        return api_key
    try:
        with open('api_key.txt', encoding='utf-8') as key_file:
            return key_file.read().strip()
    except FileNotFoundError:
        return ''


def generate_gemini_response(messages, system_context):
    api_key = get_gemini_api_key()
    if not api_key:
        return None

    contents = [
        {
            'role': 'user' if message['role'] == 'user' else 'model',
            'parts': [{'text': message['content']}],
        }
        for message in messages
    ]
    request_body = json.dumps({
        'systemInstruction': {'parts': [{'text': system_context}]},
        'contents': contents,
        'generationConfig': {'temperature': 0.4, 'maxOutputTokens': 700},
    }).encode('utf-8')
    try:
        models_url = (
            'https://generativelanguage.googleapis.com/v1beta/models?'
            + urlencode({'key': api_key})
        )
        models_request = Request(models_url, headers={'Accept': 'application/json'})
        with urlopen(models_request, timeout=20) as response:
            models_result = json.load(response)

        text_model_names = (
            'models/gemini-3.8-flash',
            'models/gemini-3.8-flash-lite',
        )
        available_text_models = set()
        for model in models_result.get('models', []):
            if not isinstance(model, dict):
                continue
            name = model.get('name')
            methods = model.get('supportedGenerationMethods', [])
            if (
                name in text_model_names
                and isinstance(methods, list)
                and 'generateContent' in methods
            ):
                available_text_models.add(name)
        ordered_model_names = [
            name for name in text_model_names if name in available_text_models
        ]

        for selected_model_name in ordered_model_names:
            generate_url = (
                f'https://generativelanguage.googleapis.com/v1beta/'
                f'{selected_model_name}:generateContent?'
                + urlencode({'key': api_key})
            )
            generate_request = Request(
                generate_url,
                data=request_body,
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            attempts = 2 if selected_model_name == text_model_names[0] else 1
            for attempt in range(attempts):
                try:
                    with urlopen(generate_request, timeout=20) as response:
                        result = json.load(response)
                except HTTPError as exc:
                    if exc.code in (429, 503):
                        if selected_model_name == text_model_names[0] and attempt == 0:
                            time.sleep(1.2)
                            continue
                    break

                parts = result['candidates'][0]['content']['parts']
                answer = '\n'.join(part['text'] for part in parts if 'text' in part).strip()
                if not answer:
                    return None
                return answer
        return None
    except (HTTPError, URLError, TimeoutError, OSError):
        return None
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError):
        return None


def build_offline_assistant_reply(question, context):
    question_lower = question.lower()
    if 'Disaster' in context:
        history = context['Historical Breakdown']
        return (
            f'For **{context["Disaster"]}**, the case record lists **{context["Casualties"]}** '
            f'casualties and describes: {context["Historical Summary"]}\n\n'
            f'**Meteorological & Geological Trigger:** '
            f'{history["Meteorological & Geological Trigger"]}\n\n'
            f'**What Led to the Collapse:** {history["What Led to the Collapse"]}\n\n'
            f'**Key Lessons & Terrain Factors:** '
            f'{history["Key Lessons & Terrain Factors"]}\n\n'
            f'Event conditions recorded here are slope {context["Slope_Angle"]:.1f}°, '
            f'{context["New_Snowfall_cm"]:.1f} cm snowfall, '
            f'{context["Temperature_C"]:.1f}°C, and '
            f'{context["Wind_Speed_kmh"]:.1f} km/h wind.'
        )

    slope = context['Slope_Angle']
    snowfall = context['New_Snowfall_cm']
    snow_depth = context['Snow_Depth_cm']
    temperature = context['Temperature_C']
    wind = context['Wind_Speed_kmh']
    risk = context['risk_p']
    drivers = context['Primary Risk Drivers']

    if any(word in question_lower for word in ('gear', 'equipment', 'kit')):
        guidance = (
            f'Carry an avalanche transceiver or beacon, a probe, a shovel, a helmet, and '
            f'layered thermal clothing, and practice using the equipment before traveling. '
            f'At {temperature:.1f}°C with {wind:.1f} km/h winds, include windproof outer '
            f'layers and warm insulation for rest stops. The estimated risk is {risk:.1f}%, '
            f'with {drivers} as the primary drivers; travel with trained partners and check '
            f'the official local avalanche bulletin.'
        )
    elif any(word in question_lower for word in ('warmer', 'warm', 'temperature', 'temp')):
        guidance = (
            f'The current air temperature is {temperature:.1f}°C. If temperatures rise '
            f'toward or above 0°C, meltwater can lubricate weak layers and reduce bonding, '
            f'increasing the chance of wet-slab instability. Monitor conditions as they '
            f'change; the current slope is {slope:.1f}°, 24-hour snowfall is '
            f'{snowfall:.1f} cm, wind is {wind:.1f} km/h, and estimated risk is '
            f'{risk:.1f}% ({drivers}).'
        )
    elif any(word in question_lower for word in (
        'trek', 'hike', 'going out', 'go out', 'go outside', 'safe', 'safety',
        'should i go', 'can i go', 'travel',
    )):
        if risk >= 50.0:
            guidance = (
                f'Trekking is not recommended right now. With a {risk:.1f}% avalanche risk, '
                f'{snowfall:.1f} cm of fresh snow on a {slope:.1f}° slope and winds of '
                f'{wind:.1f} km/h are contributing to a highly unstable snowpack. '
                f'Postpone travel and stay off steep terrain, especially slopes above 30°. '
                f'The primary risk drivers are {drivers}; check the official local avalanche '
                f'forecast before making plans.'
            )
        else:
            guidance = (
                f'The model estimates {risk:.1f}% avalanche risk, which suggests favorable '
                f'snowpack stability but does not guarantee safety. Your active conditions are '
                f'{snowfall:.1f} cm of fresh snow on a {slope:.1f}° slope with winds of '
                f'{wind:.1f} km/h. Trek only with standard backcountry vigilance, and check '
                f'the official local avalanche forecast.'
            )
    elif any(word in question_lower for word in ('why', 'risk', 'level')):
        guidance = (
            f'Your {slope:.1f}° slope increases the downslope stress on the snowpack. '
            f'{snowfall:.1f} cm of new snow adds weight before the new layer can bond with '
            f'the old snow, while winds of {wind:.1f} km/h can build dense slabs on lee '
            f'slopes. At {temperature:.1f}°C, temperature affects how snow grains bond; '
            f'warming near or above freezing can also introduce meltwater. With a snow '
            f'depth of {snow_depth:.1f} cm, the model estimates {risk:.1f}% risk, driven '
            f'primarily by {drivers}.'
        )
    else:
        guidance = (
            f'Current conditions are {slope:.1f}° slope, {snowfall:.1f} cm of new snow, '
            f'{snow_depth:.1f} cm snow depth, {temperature:.1f}°C, and {wind:.1f} km/h wind. '
            f'The model estimates {risk:.1f}% risk; primary drivers are {drivers}. '
            'Use this estimate alongside the official local avalanche forecast and field observations.'
        )

    return guidance


def close_ai_advisor():
    st.session_state.ai_chat_open = False


def submit_ai_question(question, context):
    system_context = (
        'You are an educational avalanche and backcountry safety assistant. '
        'Use the supplied context in every answer. For historical events, distinguish '
        'documented triggers from details that are not established in the case record. '
        'Explain uncertainty, never guarantee safety, and direct current-condition '
        'questions to official local avalanche forecasts and trained partners.\n'
        + '\n'.join(f'{name}: {value}' for name, value in context.items())
    )
    st.session_state.ai_messages.append({'role': 'user', 'content': question})
    assistant_reply = generate_gemini_response(
        st.session_state.ai_messages,
        system_context,
    )
    if assistant_reply is None:
        assistant_reply = build_offline_assistant_reply(question, context)
    st.session_state.ai_messages.append({
        'role': 'assistant',
        'content': assistant_reply,
    })


def render_ai_advisor(context):
    context_key = context.get('Disaster', context.get('Station', 'Predictor'))
    if st.session_state.get('ai_context_key') != context_key:
        st.session_state.ai_messages = []
        st.session_state.ai_context_key = context_key

    if st.button('🤖 AI Advisor', key='ai_advisor_launcher'):
        st.session_state.ai_chat_open = True

    if not st.session_state.ai_chat_open:
        return

    @st.dialog(
        '🏔️ AI Avalanche Safety Advisor',
        width='small',
        on_dismiss=close_ai_advisor,
    )
    def show_ai_advisor():
        summary_col, clear_col = st.columns([5, 1])
        if 'Disaster' in context:
            summary_col.markdown(
                f'**{context["Disaster"]}** · Casualties: {context["Casualties"]}  \n'
                f'Slope {context["Slope_Angle"]:.1f}° · '
                f'Snow {context["New_Snowfall_cm"]:.1f} cm · '
                f'Temp {context["Temperature_C"]:.1f}°C · '
                f'Wind {context["Wind_Speed_kmh"]:.1f} km/h'
            )
        else:
            summary_col.markdown(
                f'**Risk {context["risk_p"]:.1f}%** · '
                f'Slope {context["Slope_Angle"]:.1f}° · '
                f'Snowfall {context["New_Snowfall_cm"]:.1f} cm · '
                f'Wind {context["Wind_Speed_kmh"]:.1f} km/h · '
                f'Temp {context["Temperature_C"]:.1f}°C'
            )
        if clear_col.button('Clear', key='clear_ai_chat_dialog', use_container_width=True):
            st.session_state.ai_messages = []
            st.rerun()

        with st.container(height=280):
            if st.session_state.ai_messages:
                for message in st.session_state.ai_messages:
                    with st.chat_message(message['role']):
                        st.markdown(message['content'])
            else:
                st.caption('Ask a question to get started.')

        if 'Disaster' in context:
            quick_questions = (
                ('What triggered this disaster?', 'ai_starter_cause'),
                ('What were the key lessons?', 'ai_starter_lessons'),
                ('How did terrain affect it?', 'ai_starter_terrain'),
            )
        else:
            quick_questions = (
                ('Safe to trek now?', 'ai_starter_trek'),
                ('Why this risk %?', 'ai_starter_why'),
                ('Required gear?', 'ai_starter_gear'),
            )
        starter_cols = st.columns(3)
        starter_question = None
        for column, (label, key) in zip(starter_cols, quick_questions):
            if column.button(label, key=key, use_container_width=True):
                starter_question = label

        typed_question = st.chat_input(
            'Ask about this historical event...' if 'Disaster' in context
            else 'Ask about current conditions...',
            key='ai_assistant_input',
        )
        user_question = typed_question or starter_question
        if user_question:
            submit_ai_question(user_question, context)
            st.rerun()

    show_ai_advisor()


DISASTER_HISTORIES = {
    '1970 Huascaran Avalanche (Peru)': {
        'Meteorological & Geological Trigger': 'A magnitude 7.9 offshore earthquake is identified in the case record as the trigger. Shaking destabilized a large mass of glacier ice and snow on Mount Huascaran.',
        'What Led to the Collapse': 'The detached ice and snow accelerated down the steep mountain, entraining material as it descended and producing a destructive debris-laden avalanche that overwhelmed communities below.',
        'Key Lessons & Terrain Factors': 'The event shows that seismic hazards can trigger major snow-and-ice avalanches even without a preceding storm. Settlements on confined valley floors and established runout paths are especially exposed.',
    },
    '1962 Ranrahirca Avalanche (Peru)': {
        'Meteorological & Geological Trigger': 'The available case summary identifies a large glacial ice-and-snow release from Nevado Huascaran but does not establish a specific weather or seismic trigger.',
        'What Led to the Collapse': 'An estimated 13 million cubic yards of ice and snow broke away, rushed down the mountain, and buried Ranrahirca. The moving mass gained destructive force as it traveled through steep terrain.',
        'Key Lessons & Terrain Factors': 'Glacier source areas can threaten communities far below the visible ice. Runout corridors and valley-floor settlements require hazard mapping, monitoring, and evacuation planning.',
    },
    '1916 White Friday / Marmolada (Italy)': {
        'Meteorological & Geological Trigger': 'Heavy Alpine snowfall loaded the Dolomite slopes, followed by a sudden temperature rise of about 1°C. The historical account associates this snow loading and warming with the avalanche outbreak.',
        'What Led to the Collapse': 'The added weight and changing snow conditions contributed to large slab releases around Marmolada during the White Friday events, striking exposed positions in the mountain terrain.',
        'Key Lessons & Terrain Factors': 'Rapid accumulation followed by warming can destabilize steep slopes. High-elevation routes and camps beneath loaded start zones or within avalanche runout paths remain vulnerable.',
    },
    '1951 Winter of Terror (Swiss/Austrian Alps)': {
        'Meteorological & Geological Trigger': 'A sequence of powerful Atlantic storms brought exceptional snowfall across the Swiss and Austrian Alps during the winter of 1950–51.',
        'What Led to the Collapse': 'Repeated snowfall added load faster than the snowpack could stabilize, producing hundreds of releases; the event record describes 649 avalanches over roughly three months.',
        'Key Lessons & Terrain Factors': 'A prolonged storm cycle can create widespread, persistent instability rather than a single isolated danger period. Steep slopes above villages, roads, and mountain infrastructure need ongoing closures and risk assessment.',
    },
    '1979 Lahaul Valley Avalanche (Himachal, India)': {
        'Meteorological & Geological Trigger': 'Five consecutive days of intense Himalayan blizzards deposited substantial new snow across the Lahaul Valley.',
        'What Led to the Collapse': 'The prolonged loading overwhelmed steep slopes, including terrain around 38°, and avalanches released into the valley after successive storm days.',
        'Key Lessons & Terrain Factors': 'Back-to-back storms can keep adding stress before new and old layers bond. Steep slopes above roads and settlements, especially narrow valley corridors, demand conservative travel decisions during and after storms.',
    },
    '2021 Chamoli Rock & Ice Avalanche (India)': {
        'Meteorological & Geological Trigger': 'The case is described as the detachment of a hanging glacier and rock wedge from Ronti Peak. The summary does not identify a specific weather trigger.',
        'What Led to the Collapse': 'The falling rock-and-ice mass fragmented and mixed with snow and debris, creating a fast-moving flow that descended into the river valleys and damaged infrastructure downstream.',
        'Key Lessons & Terrain Factors': 'Avalanche-like disasters can involve interacting rock, ice, snow, and water, not only dry-snow slabs. Unstable hanging glaciers and steep, confined river valleys create hazards far downstream of the source.',
    },
    '2012 Gayari Sector Avalanche (Karakoram)': {
        'Meteorological & Geological Trigger': 'A kilometer-wide wall of glacial ice and snow collapsed near the Siachen region. The available event summary does not specify a single meteorological or geological trigger.',
        'What Led to the Collapse': 'The massive release descended onto the high-altitude Gayari military camp, burying the site under a deep and extensive avalanche deposit.',
        'Key Lessons & Terrain Factors': 'Remote high-altitude camps can sit beneath large glacier and snow start zones. Exposure to the full runout path, not just the visible slope immediately above a site, must guide siting and emergency planning.',
    },
    '1954 Blons Avalanches (Vorarlberg, Austria)': {
        'Meteorological & Geological Trigger': 'More than two metres of fresh snow fell in 24 hours while winds reached about 72 km/h, loading slopes above Blons and redistributing snow onto lee terrain.',
        'What Led to the Collapse': 'Twin powder avalanches released from the loaded slopes and swept into the village, overwhelming structures and routes in their path.',
        'Key Lessons & Terrain Factors': 'Heavy snowfall combined with strong wind can rapidly build unstable slabs. Settlements below steep start zones and inside narrow valley runouts need clear exclusion areas and reliable warning plans.',
    },
    '1910 Wellington Train Disaster (USA)': {
        'Meteorological & Geological Trigger': 'Nine days of heavy snowfall were followed by warm rain and lightning in the Cascade Mountains, adding load and changing the snowpack near Wellington Pass.',
        'What Led to the Collapse': 'A slab released above the rail line and struck two trains that had been stranded by severe weather, carrying the trains down the slope.',
        'Key Lessons & Terrain Factors': 'Railways cut into steep mountain terrain can pass directly through avalanche paths. Prolonged snowfall, rain-on-snow, and delays that leave people in runout zones compound exposure.',
    },
    '1999 Galtur Avalanche (Tyrol, Austria)': {
        'Meteorological & Geological Trigger': 'An exceptional storm deposited roughly four metres of wind-driven snow on slopes above Galtür, creating deep and unevenly distributed loading.',
        'What Led to the Collapse': 'A large avalanche released above the village and descended as a destructive powder flow into inhabited areas.',
        'Key Lessons & Terrain Factors': 'Wind-loaded start zones above settlements can produce long-running avalanches. Village-scale planning should account for historical runout paths, protective structures, and temporary evacuation during extreme loading.',
    },
    '2017 Rigopiano Hotel Avalanche (Italy)': {
        'Meteorological & Geological Trigger': 'The event summary records more than two metres of fresh snow and a cluster of central Italian earthquakes before the avalanche. The case description does not isolate the relative contribution of each factor.',
        'What Led to the Collapse': 'The snow-loaded Gran Sasso slope released and the avalanche struck the Rigopiano hotel, which was located in the path of the moving snow.',
        'Key Lessons & Terrain Factors': 'Severe snow loading and seismic activity can coincide, making attribution complex. Resorts and buildings in mountain valleys must be assessed against mapped avalanche runouts and changing winter conditions.',
    },
    '2014 Mount Everest Icefall Avalanche (Nepal)': {
        'Meteorological & Geological Trigger': 'A serac fractured from the West Shoulder of Everest. The event summary identifies this unstable glacier ice, rather than a specific weather event, as the source.',
        'What Led to the Collapse': 'The falling serac entered the Khumbu Icefall and released a large avalanche across an established climbing route.',
        'Key Lessons & Terrain Factors': 'Glacier icefalls are dynamic and can fail without a clear weather warning. Routes beneath overhanging seracs and unstable ice should be treated as exposed, with timing and route choice guided by local expertise.',
    },
}


WEATHER_STATIONS = {
    'Gulmarg, J&K, India (36°)': {
        'name': 'Gulmarg, J&K, India',
        'landmark': 'Apharwat Peak',
        'lat': 34.0484,
        'lon': 74.3805,
        'slope': 36.0,
        'depth': 140.0,
    },
    'Sonamarg / Zoji La, J&K, India (38°)': {
        'name': 'Sonamarg / Zoji La, J&K, India',
        'landmark': 'Thajiwas Glacier',
        'lat': 34.2996,
        'lon': 75.2931,
        'slope': 38.0,
        'depth': 165.0,
    },
    'Rohtang Pass / Manali, India (35°)': {
        'name': 'Rohtang Pass / Manali, India',
        'landmark': 'Pir Panjal Ridge',
        'lat': 32.3716,
        'lon': 77.2466,
        'slope': 35.0,
        'depth': 130.0,
    },
    'Lahaul & Spiti Valley, India (38°)': {
        'name': 'Lahaul & Spiti Valley, India',
        'landmark': 'Kunzum & Chandratal',
        'lat': 32.5714,
        'lon': 77.0325,
        'slope': 38.0,
        'depth': 150.0,
    },
    'Chamoli / Auli, Uttarakhand, India (42°)': {
        'name': 'Chamoli / Auli, Uttarakhand, India',
        'landmark': 'Nanda Devi Biosphere',
        'lat': 30.5358,
        'lon': 79.5663,
        'slope': 42.0,
        'depth': 125.0,
    },
    'Khumbu / Everest Base Camp, Nepal (44°)': {
        'name': 'Khumbu / Everest Base Camp, Nepal',
        'landmark': 'Khumbu Icefall',
        'lat': 28.0026,
        'lon': 86.8528,
        'slope': 44.0,
        'depth': 180.0,
    },
    'Annapurna Circuit / Thorong La, Nepal (40°)': {
        'name': 'Annapurna Circuit / Thorong La, Nepal',
        'landmark': 'Thorong La Pass',
        'lat': 28.7939,
        'lon': 83.9373,
        'slope': 40.0,
        'depth': 155.0,
    },
    'Siachen / Gayari Sector, Karakoram (41°)': {
        'name': 'Siachen / Gayari Sector, Karakoram',
        'landmark': 'Saltoro Ridge (2012 Gayari Site)',
        'lat': 35.1800,
        'lon': 76.7600,
        'slope': 41.0,
        'depth': 190.0,
    },
    'Chamonix / Mont Blanc, France (41°)': {
        'name': 'Chamonix / Mont Blanc, France',
        'landmark': 'Aiguille du Midi',
        'lat': 45.9237,
        'lon': 6.8694,
        'slope': 41.0,
        'depth': 175.0,
    },
    'Zermatt / Matterhorn, Switzerland (39°)': {
        'name': 'Zermatt / Matterhorn, Switzerland',
        'landmark': 'Gornergrat Ridge',
        'lat': 46.0207,
        'lon': 7.7491,
        'slope': 39.0,
        'depth': 160.0,
    },
    'Davos / Graubünden, Switzerland (39°)': {
        'name': 'Davos / Graubünden, Switzerland',
        'landmark': 'Parsenn Ridge (1951 Winter of Terror)',
        'lat': 46.8000,
        'lon': 9.8300,
        'slope': 39.0,
        'depth': 165.0,
    },
    "St. Anton / Arlberg, Austria (37°)": {
        'name': 'St. Anton / Arlberg, Austria',
        'landmark': 'Valluga Peak',
        'lat': 47.1296,
        'lon': 10.2682,
        'slope': 37.0,
        'depth': 150.0,
    },
    'Blons / Vorarlberg, Austria (37°)': {
        'name': 'Blons / Vorarlberg, Austria',
        'landmark': 'Grosses Walsertal (1954 Blons Site)',
        'lat': 47.2200,
        'lon': 9.8200,
        'slope': 37.0,
        'depth': 145.0,
    },
    'Galtür / Paznaun Valley, Austria (36°)': {
        'name': 'Galtür / Paznaun Valley, Austria',
        'landmark': 'Grieskogel Peak (1999 Galtür Site)',
        'lat': 46.9681,
        'lon': 10.1875,
        'slope': 36.0,
        'depth': 150.0,
    },
    "Cortina d'Ampezzo / Dolomites, Italy (38°)": {
        'name': "Cortina d'Ampezzo / Dolomites, Italy",
        'landmark': 'Tofana di Mezzo',
        'lat': 46.5405,
        'lon': 12.1357,
        'slope': 38.0,
        'depth': 135.0,
    },
    'Marmolada / Dolomites, Italy (42°)': {
        'name': 'Marmolada / Dolomites, Italy',
        'landmark': 'Punta Penia (1916 White Friday Site)',
        'lat': 46.4333,
        'lon': 11.8500,
        'slope': 42.0,
        'depth': 155.0,
    },
    'Gran Sasso / Rigopiano, Italy (35°)': {
        'name': 'Gran Sasso / Rigopiano, Italy',
        'landmark': 'Monte Siella (2017 Rigopiano Site)',
        'lat': 42.4300,
        'lon': 13.7800,
        'slope': 35.0,
        'depth': 140.0,
    },
    'Banff / Lake Louise, Canada (37°)': {
        'name': 'Banff / Lake Louise, Canada',
        'landmark': 'bow Summit',
        'lat': 51.4254,
        'lon': -116.1773,
        'slope': 37.0,
        'depth': 145.0,
    },
    'Aspen / Maroon Bells, Colorado, USA (38°)': {
        'name': 'Aspen / Maroon Bells, Colorado, USA',
        'landmark': 'Elk Mountains',
        'lat': 39.0708,
        'lon': -106.9890,
        'slope': 38.0,
        'depth': 140.0,
    },
    'Mount Rainier, Washington, USA (40°)': {
        'name': 'Mount Rainier, Washington, USA',
        'landmark': 'Camp Muir',
        'lat': 46.8523,
        'lon': -121.7603,
        'slope': 40.0,
        'depth': 190.0,
    },
    'Stevens Pass / Wellington, WA, USA (40°)': {
        'name': 'Stevens Pass / Wellington, WA, USA',
        'landmark': 'Cascade Crest (1910 Wellington Site)',
        'lat': 47.7462,
        'lon': -121.1329,
        'slope': 40.0,
        'depth': 180.0,
    },
    'Denali Base Camp, Alaska, USA (43°)': {
        'name': 'Denali Base Camp, Alaska, USA',
        'landmark': 'Kahiltna Glacier',
        'lat': 63.0692,
        'lon': -151.0070,
        'slope': 43.0,
        'depth': 210.0,
    },
    'Torres del Paine / Patagonia, Chile (39°)': {
        'name': 'Torres del Paine / Patagonia, Chile',
        'landmark': 'Base Las Torres',
        'lat': -50.9423,
        'lon': -73.4068,
        'slope': 39.0,
        'depth': 130.0,
    },
    'Huascarán / Huaraz, Peru (45°)': {
        'name': 'Huascarán / Huaraz, Peru',
        'landmark': 'Nevado Huascarán (Cordillera Blanca)',
        'lat': -9.1219,
        'lon': -77.6042,
        'slope': 45.0,
        'depth': 185.0,
    },
    'Niseko / Mount Yotei, Hokkaido, Japan (36°)': {
        'name': 'Niseko / Mount Yotei, Hokkaido, Japan',
        'landmark': 'Annupuri Bowl',
        'lat': 42.8048,
        'lon': 140.6874,
        'slope': 36.0,
        'depth': 200.0,
    },
    'Aoraki / Mount Cook, New Zealand (41°)': {
        'name': 'Aoraki / Mount Cook, New Zealand',
        'landmark': 'Tasman Glacier',
        'lat': -43.5950,
        'lon': 170.1418,
        'slope': 41.0,
        'depth': 165.0,
    },
}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_station_weather(api_key, latitude, longitude):
    query = urlencode({
        'lat': latitude,
        'lon': longitude,
        'appid': api_key,
        'units': 'metric',
    })
    url = f'https://api.openweathermap.org/data/2.5/weather?{query}'

    try:
        with urlopen(url, timeout=8) as response:
            return json.load(response)
    except HTTPError as exc:
        raise WeatherFetchError(f'OpenWeatherMap returned HTTP {exc.code}.') from exc
    except URLError as exc:
        raise WeatherFetchError(f'OpenWeatherMap could not be reached: {exc.reason}.') from exc
    except TimeoutError as exc:
        raise WeatherFetchError('The OpenWeatherMap request timed out.') from exc
    except json.JSONDecodeError as exc:
        raise WeatherFetchError('OpenWeatherMap returned invalid JSON.') from exc


@st.cache_data(ttl=900, show_spinner=False)
def fetch_station_forecast(api_key, latitude, longitude):
    query = urlencode({
        'lat': latitude,
        'lon': longitude,
        'appid': api_key,
        'units': 'metric',
    })
    url = f'https://api.openweathermap.org/data/2.5/forecast?{query}'

    try:
        with urlopen(url, timeout=8) as response:
            return json.load(response)
    except HTTPError as exc:
        raise WeatherFetchError(f'OpenWeatherMap returned HTTP {exc.code}.') from exc
    except URLError as exc:
        raise WeatherFetchError(f'OpenWeatherMap could not be reached: {exc.reason}.') from exc
    except TimeoutError as exc:
        raise WeatherFetchError('The OpenWeatherMap forecast request timed out.') from exc
    except json.JSONDecodeError as exc:
        raise WeatherFetchError('OpenWeatherMap returned invalid forecast JSON.') from exc
    except OSError as exc:
        raise WeatherFetchError(f'OpenWeatherMap forecast could not be reached: {exc}.') from exc


def build_prediction_report(latest_assessment, history):
    history_keys = (
        'Timestamp', 'Slope', 'New_Snow', 'Snow_Depth', 'Temp', 'Wind', 'Risk_%', 'Verdict'
    )
    try:
        from fpdf import FPDF
    except ImportError:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Latest Assessment'])
        writer.writerow(['Timestamp', latest_assessment['Timestamp']])
        writer.writerow(['Slope', latest_assessment['Slope']])
        writer.writerow(['New Snow', latest_assessment['New_Snow']])
        writer.writerow(['Snow Depth', latest_assessment['Snow_Depth']])
        writer.writerow(['Temperature', latest_assessment['Temp']])
        writer.writerow(['Wind', latest_assessment['Wind']])
        writer.writerow(['Risk %', latest_assessment['Risk_%']])
        writer.writerow(['Verdict', latest_assessment['Verdict']])
        writer.writerow([])
        writer.writerow(history_keys)
        for scenario in history:
            writer.writerow([scenario.get(key, '') for key in history_keys])
        return output.getvalue().encode('utf-8'), 'text/csv', 'avalanche_prediction_report.csv'

    pdf = FPDF(orientation='L', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Avalanche Prediction Report', ln=1)
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 8, 'Latest Assessment', ln=1)
    pdf.set_font('Arial', '', 10)
    for label, key in (
        ('Timestamp', 'Timestamp'),
        ('Slope', 'Slope'),
        ('New Snow', 'New_Snow'),
        ('Snow Depth', 'Snow_Depth'),
        ('Temperature', 'Temp'),
        ('Wind', 'Wind'),
        ('Risk %', 'Risk_%'),
        ('Verdict', 'Verdict'),
    ):
        value = str(latest_assessment[key]).encode('latin-1', 'replace').decode('latin-1')
        pdf.cell(0, 6, f'{label}: {value}', ln=1)

    pdf.ln(3)
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 8, 'Logged Scenarios', ln=1)
    widths = [32, 22, 26, 28, 20, 20, 24, 75]
    pdf.set_font('Arial', 'B', 7)
    headers = ['Timestamp', 'Slope', 'New Snow', 'Snow Depth', 'Temp', 'Wind', 'Risk %', 'Verdict']
    for header, width in zip(headers, widths):
        pdf.cell(width, 7, header, border=1, align='C')
    pdf.ln()
    pdf.set_font('Arial', '', 7)
    for scenario in history:
        for key, width in zip(
            history_keys,
            widths,
        ):
            value = str(scenario.get(key, '')).encode('latin-1', 'replace').decode('latin-1')
            pdf.cell(width, 7, value[:42], border=1)
        pdf.ln()
    pdf_content = pdf.output(dest='S')
    if isinstance(pdf_content, str):
        pdf_content = pdf_content.encode('latin-1')
    elif isinstance(pdf_content, bytearray):
        pdf_content = bytes(pdf_content)
    return pdf_content, 'application/pdf', 'avalanche_prediction_report.pdf'


if 'page' not in st.session_state: st.session_state.page = 'Dashboard'
if 'nav_collapsed' not in st.session_state: st.session_state.nav_collapsed = False
if 'subtab' not in st.session_state: st.session_state.subtab = 'Predictor'
if 'sel_idx' not in st.session_state: st.session_state.sel_idx = 0
if 'u_temp' not in st.session_state: st.session_state.u_temp = 'Celsius (°C)'
if 'u_snow' not in st.session_state: st.session_state.u_snow = 'Centimeters (cm)'
if 'u_wind' not in st.session_state: st.session_state.u_wind = 'km/h'
if st.session_state.get('live_station') not in WEATHER_STATIONS:
    old_station = st.session_state.get('telemetry_station')
    st.session_state.live_station = (
        old_station if old_station in WEATHER_STATIONS else next(iter(WEATHER_STATIONS))
    )
if 'live_world_view' not in st.session_state:
    st.session_state.live_world_view = True
if 'pred_history' not in st.session_state:
    st.session_state.pred_history = []
if 'ai_messages' not in st.session_state:
    st.session_state.ai_messages = []
if 'ai_chat_open' not in st.session_state:
    st.session_state.ai_chat_open = False

mtn_url = open('mtn_uri.txt').read().strip()

css = """<style>
.block-container, [data-testid='stMainBlockContainer'] { padding-top: 4.3rem !important; padding-bottom: 1.5rem !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #040c18 !important; background-image: none !important; color: #ffffff !important; }
div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type {
    overflow: visible !important;
}
div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child {
    position: sticky !important;
    top: 4.3rem !important;
    align-self: flex-start !important;
    height: fit-content !important;
    z-index: 10 !important;
}
div[data-testid="stMainBlockContainer"] div[data-testid="stHorizontalBlock"]:first-of-type > div[data-testid="stColumn"]:first-child [data-testid="stVerticalBlockBorderWrapper"] > div {
    display: flex !important;
    flex-direction: column !important;
    min-height: 76vh !important;
}
section[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none !important;
}
div.st-key-custom_nav_panel {
    background: #061122 !important;
    border: 1px solid rgba(56, 189, 248, 0.16) !important;
    border-radius: 24px !important;
    padding: 14px 12px !important;
    min-height: calc(100vh - 5rem) !important;
}
div.st-key-custom_nav_panel [data-testid="stButton"] button {
    background: rgba(12, 29, 56, 0.62) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(125, 211, 252, 0.18) !important;
    color: #e2e8f0 !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06) !important;
}
div.st-key-custom_nav_panel [data-testid="stButton"] button[kind="primary"] {
    background: rgba(37, 99, 235, 0.85) !important;
    border: 1px solid rgba(125, 211, 252, 0.72) !important;
    color: #ffffff !important;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.38), inset 0 1px 0 rgba(255,255,255,0.18) !important;
}
div.st-key-custom_nav_panel [data-testid="stButton"] button:hover {
    border-color: rgba(125, 211, 252, 0.7) !important;
    background: rgba(18, 54, 94, 0.78) !important;
}
div.st-key-ai_advisor_launcher {
    position: fixed !important;
    bottom: 26px !important;
    right: 28px !important;
    z-index: 9999 !important;
    width: max-content !important;
}
div.st-key-ai_advisor_launcher button {
    border: 1px solid rgba(125, 211, 252, 0.55) !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, #1d4ed8, #0284c7) !important;
    color: #ffffff !important;
    box-shadow: 0 10px 28px rgba(2, 132, 199, 0.55) !important;
    padding: 12px 20px !important;
    white-space: nowrap !important;
}
div.st-key-ai_advisor_launcher button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 32px rgba(2, 132, 199, 0.68) !important;
}
div.st-key-custom_nav_panel .nav-brand svg {
    display: block;
    margin: 0 auto 4px;
}
div.st-key-custom_nav_panel .nav-title {
    text-align: center;
    font-size: 1.35rem;
    font-weight: 900;
    color: #ffffff;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
}
h1, h2, h3, h4, p, span, label { color: #ffffff !important; }
.hero-wrap { position: relative; overflow: hidden; background: #061326; border: 1px solid rgba(56, 189, 248, 0.28); border-left: 5px solid #38bdf8; border-radius: 26px !important; padding: 26px 32px; margin-bottom: 18px; box-shadow: 0 18px 40px rgba(0, 0, 0, 0.6); }
.hero-overlay { position: absolute; inset: 0; background: linear-gradient(90deg, rgba(6, 18, 36, 0.98) 0%, rgba(7, 21, 42, 0.86) 36%, rgba(8, 22, 44, 0.22) 58%, rgba(8, 22, 44, 0.05) 100%); z-index: 1; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"], div[style*="border: 1px solid"], div[style*="border:1px solid"] {
    background-color: #0a1930 !important;
    background-image: radial-gradient(circle at 82% 88%, rgba(56, 189, 248, 0.18) 0%, transparent 55%), radial-gradient(circle at 18% 12%, rgba(96, 165, 250, 0.16) 0%, transparent 50%), linear-gradient(155deg, rgba(18, 41, 77, 0.88) 0%, rgba(9, 22, 44, 0.94) 100%) !important;
    backdrop-filter: blur(24px) saturate(140%) !important; -webkit-backdrop-filter: blur(24px) saturate(140%) !important;
    border: 1px solid rgba(125, 211, 252, 0.24) !important; border-top: 1.5px solid rgba(186, 230, 253, 0.36) !important; border-radius: 28px !important; padding: 20px 22px 24px 22px !important;
    box-shadow: 0 20px 44px rgba(0, 0, 0, 0.65), inset 0 1px 1px rgba(255, 255, 255, 0.14), inset 0 0 36px rgba(56, 189, 248, 0.08) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"], div[style*="border: 1px solid"] div[style*="border: 1px solid"], div[style*="border:1px solid"] div[style*="border:1px solid"] {
    background: linear-gradient(180deg, rgba(8, 19, 38, 0.82) 0%, rgba(5, 13, 27, 0.92) 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.16) !important; border-radius: 20px !important; padding: 14px 18px !important;
    box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.45), 0 6px 14px rgba(0, 0, 0, 0.3) !important;
}
div[data-testid="stNumberInput"] { max-width: 85% !important; width: 85% !important; margin: 6px auto 10px auto !important; }
div[data-testid="stNumberInput"] input { font-size: 1.15rem !important; font-weight: 700 !important; }
div.stButton > button { border-radius: 16px !important; font-weight: 700 !important; padding: 10px 18px !important; transition: all 0.2s ease !important; }
div.stButton > button[kind="primary"] { background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 100%) !important; border: 1px solid #60a5fa !important; color: #ffffff !important; box-shadow: 0 6px 20px rgba(37, 99, 235, 0.5) !important; }
div.stButton > button[kind="secondary"] { background: #0c1d38 !important; border: 1px solid rgba(56, 189, 248, 0.2) !important; color: #cbd5e1 !important; }
div.stButton > button[kind="secondary"]:hover { border-color: #38bdf8 !important; color: #ffffff !important; }
.risk-high-card { position: relative; overflow: hidden; background: #7f1d1d; border: 1.5px solid #f87171; border-radius: 20px !important; padding: 18px 22px; margin-top: 6px; margin-bottom: 10px; box-shadow: 0 12px 28px rgba(220, 38, 38, 0.42); }
.risk-high-ov { position: absolute; inset: 0; background: linear-gradient(95deg, rgba(127, 29, 29, 0.96) 0%, rgba(153, 27, 27, 0.72) 48%, rgba(127, 29, 29, 0.15) 100%); z-index: 1; }
.risk-low-card { position: relative; overflow: hidden; background: #14532d; border: 1.5px solid #4ade80; border-radius: 20px !important; padding: 18px 22px; margin-top: 6px; margin-bottom: 10px; box-shadow: 0 12px 28px rgba(34, 197, 94, 0.42); }
.risk-low-ov { position: absolute; inset: 0; background: linear-gradient(95deg, rgba(20, 83, 45, 0.96) 0%, rgba(22, 101, 52, 0.72) 48%, rgba(20, 83, 45, 0.15) 100%); z-index: 1; }
.safety-box { position: relative; overflow: hidden; background: #0b1d36; border: 1px solid rgba(56, 189, 248, 0.28); width: 100%; max-width: 100%; margin-top: auto !important; margin-bottom: auto !important; border-radius: 20px !important; padding: 16px 12px 54px 12px; text-align: center; box-shadow: 0 10px 24px rgba(0, 0, 0, 0.45); }
.safety-ov { position: absolute; inset: 0; background: linear-gradient(180deg, rgba(11, 29, 54, 0.92) 0%, rgba(11, 29, 54, 0.62) 55%, rgba(11, 29, 54, 0.15) 100%); z-index: 1; }
div[data-testid="stPlotlyChart"] { background: transparent !important; }
</style>"""
st.markdown(css, unsafe_allow_html=True)
if st.session_state.nav_collapsed:
    st.markdown(
        """<style>
        div[data-testid="stHorizontalBlock"] > div:first-child div.stButton > button {
            padding-left: 0px !important;
            padding-right: 0px !important;
            display: flex !important;
            justify-content: center !important;
            align-items: center !important;
            width: 100% !important;
        }
        div[data-testid="stHorizontalBlock"] > div:first-child div.stButton > button p {
            margin: 0 auto !important;
            text-align: center !important;
        }
        div[data-testid="stHorizontalBlock"] > div:first-child .nav-brand {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
        }
        div[data-testid="stHorizontalBlock"] > div:first-child .nav-brand svg {
            margin-left: auto !important;
            margin-right: auto !important;
        }
        </style>""",
        unsafe_allow_html=True,
    )
model = joblib.load('avalanche_model.pkl')

nav_col, main_col = st.columns(
    [0.27, 3.73] if st.session_state.nav_collapsed else [0.72, 3.28],
    gap='medium',
)
with nav_col.container(key='custom_nav_panel'):
    if st.button(
        '»' if st.session_state.nav_collapsed else '«',
        key='nav_collapse_toggle',
        help='Expand navigation' if st.session_state.nav_collapsed else 'Collapse navigation',
        use_container_width=True,
    ):
        st.session_state.nav_collapsed = not st.session_state.nav_collapsed
        st.rerun()

    logo_size = 34 if st.session_state.nav_collapsed else 64
    logo_markup = (
        f'<div class="nav-brand" style="text-align:center;padding:8px 0 18px 0;">'
        f'<svg width="{logo_size}" height="{int(logo_size * 0.6875)}" viewBox="0 0 120 80" style="margin-bottom:4px;">'
        '<polygon points="10,75 48,14 78,58 95,32 115,75" fill="#0284c7"/>'
        '<polygon points="48,14 31,42 43,37 49,47 57,36 65,43" fill="#ffffff"/>'
        '<polygon points="95,32 84,50 92,47 96,54 103,46 108,51" fill="#e0f2fe"/>'
        '<polygon points="48,14 49,47 65,43" fill="#7dd3fc" opacity="0.75"/>'
        '</svg>'
    )
    if not st.session_state.nav_collapsed:
        logo_markup += '<div class="nav-title">Avalanche<br>Predictor</div>'
    logo_markup += '</div>'
    st.markdown(logo_markup, unsafe_allow_html=True)

    if st.session_state.nav_collapsed:
        if st.button('🏠', key='nav_dashboard_icon', help='Dashboard', use_container_width=True):
            st.session_state.page = 'Dashboard'
            st.rerun()
        if st.button('📖', key='nav_about_icon', help='About', use_container_width=True):
            st.session_state.page = 'About'
            st.rerun()
        if st.button('⚙️', key='nav_settings_icon', help='Settings', use_container_width=True):
            st.session_state.page = 'Settings'
            st.rerun()
    else:
        if st.button('🏠  Dashboard', key='nav_dashboard', use_container_width=True, type='primary' if st.session_state.page == 'Dashboard' else 'secondary'):
            st.session_state.page = 'Dashboard'
            st.rerun()
        if st.button('📖  About', key='nav_about', use_container_width=True, type='primary' if st.session_state.page == 'About' else 'secondary'):
            st.session_state.page = 'About'
            st.rerun()
        if st.button('⚙️  Settings', key='nav_settings', use_container_width=True, type='primary' if st.session_state.page == 'Settings' else 'secondary'):
            st.session_state.page = 'Settings'
            st.rerun()

        st.markdown(
            f'<div class="safety-box"><img src="{mtn_url}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center bottom;z-index:0;"><div class="safety-ov"></div><div style="position:relative;z-index:2;"><div style="font-size:1.8rem;">❄️</div><div style="font-weight:800;font-size:1.05rem;margin:6px 0;color:#ffffff;">Safety First</div><div style="font-size:0.86rem;color:#e2e8f0;">Plan Smart.<br>Stay Safe.</div></div></div>',
            unsafe_allow_html=True,
        )

with main_col:
    now_str = datetime.now().strftime('%b %d, %Y • %H:%M')
    if st.session_state.page == 'Dashboard' and st.session_state.subtab == 'Live':
        status_pill = (
            f'<div style="background:rgba(6,16,33,0.82);backdrop-filter:blur(14px);'
            f'border:1px solid rgba(56,189,248,0.35);border-radius:999px;padding:4px 11px;'
            f'display:flex;align-items:center;gap:9px;font-size:0.75rem;'
            f'margin-top:-12px;margin-right:-6px;'
            f'box-shadow:0 4px 12px rgba(0,0,0,0.55);">'
            f'<span style="width:7px;height:7px;border-radius:50%;background:#22c55e;'
            f'box-shadow:0 0 8px #22c55e;flex:0 0 7px;"></span>'
            f'<span style="color:#ffffff;font-weight:700;">Live Data</span>'
            f'<span style="width:1px;height:13px;background:rgba(255,255,255,0.2);'
            f'flex:0 0 1px;"></span>'
            f'<span>📅 {now_str}</span></div>'
        )
    else:
        status_pill = (
            f'<div style="background:rgba(6,16,33,0.82);backdrop-filter:blur(12px);'
            f'border:1px solid rgba(56,189,248,0.35);padding:4px 11px;border-radius:20px;'
            f'font-size:0.75rem;margin-top:-12px;margin-right:-6px;'
            f'box-shadow:0 4px 12px rgba(0,0,0,0.55);">'
            f'📅 {now_str}</div>'
        )
    hero_copy = {
        'Dashboard': (
            'Avalanche Predictor',
            'Meteorological Radar Risk Assessment & Historical Avalanche Telemetry',
        ),
        'About': (
            'About & Model Architecture',
            'Random Forest Methodology, Snowpack Physics & Backcountry Safety Guidelines',
        ),
        'Settings': (
            'System Preferences & Units',
            'Configure Global Measurement Scales & Telemetry Display Formats',
        ),
    }
    hero_title, hero_subtitle = hero_copy[st.session_state.page]
    st.markdown(f'<div class="hero-wrap"><img src="{mtn_url}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:right 22%;filter:contrast(1.15);z-index:0;"><div class="hero-overlay"></div><div style="position:relative;z-index:2;display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;"><div><div style="font-size:2.3rem;font-weight:900;color:#ffffff;text-shadow:0 2px 10px rgba(0,0,0,0.8);">{hero_title}</div><div style="font-size:1.05rem;color:#e2e8f0;text-shadow:0 1px 6px rgba(0,0,0,0.85);">{hero_subtitle}</div></div>{status_pill}</div></div>', unsafe_allow_html=True)

    if st.session_state.page == 'Settings':
        with st.container(border=True):
            st.markdown('### ⚙️ Measurement Unit Preferences')
            st.caption('Select your preferred units below. All dashboard controls and telemetry will convert automatically.')
            s1, s2, s3 = st.columns(3)
            st.session_state.u_temp = s1.selectbox('🌡️ Temperature Unit', ['Celsius (°C)', 'Fahrenheit (°F)'], index=0 if 'Celsius' in st.session_state.u_temp else 1)
            st.session_state.u_snow = s2.selectbox('❄️ Snowfall & Depth Unit', ['Centimeters (cm)', 'Inches (in)'], index=0 if 'Centimeters' in st.session_state.u_snow else 1)
            st.session_state.u_wind = s3.selectbox('💨 Wind Speed Unit', ['km/h', 'mph'], index=0 if st.session_state.u_wind == 'km/h' else 1)
            st.success(f'✅ Active Units: **{st.session_state.u_temp}**, **{st.session_state.u_snow}**, and **{st.session_state.u_wind}**. Click **Dashboard** on the left to use them!')

    elif st.session_state.page == 'About':
        a1, a2 = st.columns([1.3, 1])
        with a1.container(border=True):
            st.markdown('#### 🧠 How the AI/ML Model Works')
            st.markdown('<p style="color:#e2e8f0;line-height:1.6;"><b>Avalanche Predictor</b> uses a supervised <b>Random Forest Classifier</b> trained on 1,000 meteorological and terrain observations (achieving <b>98.0% test accuracy</b>) to estimate snowpack instability in real time.</p>', unsafe_allow_html=True)
            st.markdown('#### 📊 Key Input Parameters')
            st.markdown('<ul style="color:#e2e8f0;line-height:1.7;"><li><b>Slope Angle (15°–55°):</b> Avalanches most frequently release on steep slopes between 30° and 45°.</li><li><b>24h New Snowfall:</b> Rapid accumulation adds sudden weight before underlying snow layers can bond.</li><li><b>Total Snow Depth:</b> Deeper snowpacks bury terrain anchors and support larger slab propagation.</li><li><b>Air Temperature:</b> Sudden warming near or above freezing weakens snow crystal bonds.</li><li><b>Wind Speed:</b> Strong winds transport loose snow onto leeward slopes, forming unstable wind slabs.</li></ul>', unsafe_allow_html=True)
            st.markdown(
                '<div style="background:rgba(15,35,66,0.58);backdrop-filter:blur(14px);'
                '-webkit-backdrop-filter:blur(14px);border:1px solid rgba(125,211,252,0.24);'
                'border-radius:14px;padding:12px 14px;margin-top:12px;color:#e2e8f0;'
                'line-height:1.65;">'
                '<div style="font-weight:800;color:#ffffff;margin-bottom:4px;">'
                '📌 Learned Critical Risk Boundaries</div>'
                'The Random Forest decision trees identified sharp snowpack instability '
                'transitions around <b>Slope Angle &gt; 30°</b>, '
                '<b>24h New Snowfall &gt; 20 cm</b>, '
                '<b>Wind Speed &gt; 40 km/h</b>, and '
                '<b>Air Temperature &gt; -2°C</b>.</div>',
                unsafe_allow_html=True,
            )
        with a2.container(border=True):
            st.markdown('#### ⚠️ Safety & Disclaimer')
            st.markdown('<p style="color:#e2e8f0;line-height:1.6;">This application is an educational AI/ML decision-support prototype. Always consult official regional avalanche bulletins (such as CAIC, SLF, or DGRE) and carry proper backcountry rescue gear (beacon, probe, shovel) before entering avalanche terrain.</p>', unsafe_allow_html=True)
            st.markdown('#### 🛠️ Tech Stack')
            st.markdown('<p style="color:#38bdf8;font-weight:700;">Python • Scikit-Learn • Pandas • Plotly • Streamlit</p>', unsafe_allow_html=True)


    else:
        b_col1, b_col2, b_col3 = st.columns([1.2, 2.0, 1.8])
        if b_col1.button('⚡ Avalanche Predictor', use_container_width=True, type='primary' if st.session_state.subtab == 'Predictor' else 'secondary'):
            st.session_state.subtab = 'Predictor'
            st.rerun()
        if b_col2.button('🌍 Historical Avalanches (12 Major Events)', use_container_width=True, type='primary' if st.session_state.subtab == 'Historical' else 'secondary'):
            st.session_state.subtab = 'Historical'
            st.rerun()
        if b_col3.button('🛰️ Live Global Mountain Telemetry', use_container_width=True, type='primary' if st.session_state.subtab == 'Live' else 'secondary'):
            st.session_state.subtab = 'Live'
            st.rerun()

        st.write('')

        if st.session_state.subtab == 'Predictor':
            is_f = 'Fahrenheit' in st.session_state.u_temp
            is_in = 'Inches' in st.session_state.u_snow
            is_mph = st.session_state.u_wind == 'mph'
            predictor_keys = predictor_widget_keys(is_f, is_in, is_mph)
            t_lbl, t_min, t_max, t_def = ('°F', -4.0, 41.0, 26.6) if is_f else ('°C', -20.0, 5.0, -3.0)
            s_lbl, sn_max, sn_def, dp_min, dp_max, dp_def = ('in', 31.5, 9.8, 8.0, 98.5, 47.2) if is_in else ('cm', 80.0, 25.0, 20.0, 250.0, 120.0)
            w_lbl, w_max, w_def = ('mph', 50.0, 28.0) if is_mph else ('km/h', 80.0, 45.0)
            predictor_defaults = {
                'slope': 35.0,
                'temp': t_def,
                'snow': sn_def,
                'wind': w_def,
                'depth': dp_def,
            }
            for parameter, default_value in predictor_defaults.items():
                for widget_key in predictor_keys[parameter]:
                    if widget_key not in st.session_state:
                        st.session_state[widget_key] = default_value

            col_l, col_r = st.columns([1.35, 1])
            with col_l.container(border=True):
                st.markdown('#### 🎛️ Environmental Parameters')
                st.caption('Adjust the values via keyboard or slider to assess avalanche risk')
                r1c1, r1c2 = st.columns(2)
                with r1c1.container(border=True):
                    st.markdown('**📐 Slope Angle (deg)**')
                    slope_num = st.number_input(
                        'n1', min_value=15.0, max_value=55.0, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['slope'][0],
                        on_change=sync_predictor_control,
                        args=predictor_keys['slope'],
                    )
                    slope = st.slider(
                        's1', min_value=15.0, max_value=55.0, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['slope'][1],
                        on_change=sync_predictor_control,
                        args=predictor_keys['slope'][::-1],
                    )
                with r1c2.container(border=True):
                    st.markdown(f'**🌡️ Air Temperature ({t_lbl})**')
                    temp_num = st.number_input(
                        'n4', min_value=t_min, max_value=t_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['temp'][0],
                        on_change=sync_predictor_control,
                        args=predictor_keys['temp'],
                    )
                    temp_u = st.slider(
                        's4', min_value=t_min, max_value=t_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['temp'][1],
                        on_change=sync_predictor_control,
                        args=predictor_keys['temp'][::-1],
                    )

                r2c1, r2c2 = st.columns(2)
                with r2c1.container(border=True):
                    st.markdown(f'**❄️ 24h New Snowfall ({s_lbl})**')
                    snow_num = st.number_input(
                        'n2', min_value=0.0, max_value=sn_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['snow'][0],
                        on_change=sync_predictor_control,
                        args=predictor_keys['snow'],
                    )
                    snow_u = st.slider(
                        's2', min_value=0.0, max_value=sn_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['snow'][1],
                        on_change=sync_predictor_control,
                        args=predictor_keys['snow'][::-1],
                    )
                with r2c2.container(border=True):
                    st.markdown(f'**💨 Wind Speed ({w_lbl})**')
                    wind_num = st.number_input(
                        'n5', min_value=0.0, max_value=w_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['wind'][0],
                        on_change=sync_predictor_control,
                        args=predictor_keys['wind'],
                    )
                    wind_u = st.slider(
                        's5', min_value=0.0, max_value=w_max, step=0.5,
                        label_visibility='collapsed',
                        key=predictor_keys['wind'][1],
                        on_change=sync_predictor_control,
                        args=predictor_keys['wind'][::-1],
                    )

                with st.container(border=True):
                    st.markdown(f'**📏 Total Snow Depth ({s_lbl})**')
                    depth_num = st.number_input(
                        'n3', min_value=dp_min, max_value=dp_max, step=1.0,
                        label_visibility='collapsed',
                        key=predictor_keys['depth'][0],
                        on_change=sync_predictor_control,
                        args=predictor_keys['depth'],
                    )
                    depth_u = st.slider(
                        's3', min_value=dp_min, max_value=dp_max, step=1.0,
                        label_visibility='collapsed',
                        key=predictor_keys['depth'][1],
                        on_change=sync_predictor_control,
                        args=predictor_keys['depth'][::-1],
                    )

            temp_c = (temp_u - 32.0) * 5.0 / 9.0 if is_f else temp_u
            snow_cm = snow_u * 2.54 if is_in else snow_u
            depth_cm = depth_u * 2.54 if is_in else depth_u
            wind_kmh = wind_u * 1.60934 if is_mph else wind_u

            df_in = pd.DataFrame([[slope, snow_cm, depth_cm, temp_c, wind_kmh]], columns=['Slope_Angle','New_Snowfall_cm','Snow_Depth_cm','Temperature_C','Wind_Speed_kmh'])
            pred = int(model.predict(df_in).item())
            probs = model.predict_proba(df_in).flatten()
            risk_p = float(probs[-1] * 100)
            safe_p = 100.0 - risk_p
            verdict_label = 'HIGH RISK' if pred == 1 else 'LOW RISK'
            latest_assessment = {
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Slope': round(float(slope), 1),
                'New_Snow': round(float(snow_cm), 1),
                'Snow_Depth': round(float(depth_cm), 1),
                'Temp': round(float(temp_c), 1),
                'Wind': round(float(wind_kmh), 1),
                'Risk_%': round(risk_p, 1),
                'Verdict': verdict_label,
            }
            active_risk_factors = []
            if slope > 30.0:
                active_risk_factors.append(((slope - 30.0) / 30.0, f'Slope {slope:.1f}°'))
            if snow_cm > 20.0:
                active_risk_factors.append(((snow_cm - 20.0) / 20.0, f'24h snow {snow_cm:.1f} cm'))
            if wind_kmh > 40.0:
                active_risk_factors.append(((wind_kmh - 40.0) / 40.0, f'Wind {wind_kmh:.1f} km/h'))
            if temp_c > -2.0:
                active_risk_factors.append(((temp_c + 2.0) / 2.0, f'Temperature {temp_c:.1f}°C'))
            primary_risk_drivers = ' · '.join(
                factor for _, factor in sorted(active_risk_factors, reverse=True)[:2]
            ) or 'All terrain & weather indicators within stable limits'

            with col_r.container(border=True):
                st.markdown('#### 🛡️ Risk Probability')
                st.caption('Based on current conditions')
                fig = go.Figure(data=[go.Pie(labels=['Avalanche Risk %', 'Stability %'], values=[risk_p, safe_p], hole=0.52, marker=dict(colors=['#ef4444', '#22c55e'], line=dict(color='rgba(0,0,0,0)', width=0)), textfont=dict(color='#ffffff', size=16))])
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=True, legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#ffffff', size=13)), margin=dict(t=15, b=10, l=10, r=10), height=262)
                st.plotly_chart(fig, width='stretch')
                verdict = f'<div class="risk-high-card"><img src="{mtn_url}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:right 20%;z-index:0;"><div class="risk-high-ov"></div><div style="position:relative;z-index:2;"><div style="font-size:1.38rem;font-weight:900;color:#ffffff;">⚠️ High Avalanche Risk ({risk_p:.1f}%)</div><div style="font-size:0.96rem;color:#fecaca;margin-top:4px;">Extreme caution required in the area.</div></div></div>' if pred == 1 else f'<div class="risk-low-card"><img src="{mtn_url}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:right 20%;z-index:0;"><div class="risk-low-ov"></div><div style="position:relative;z-index:2;"><div style="font-size:1.38rem;font-weight:900;color:#ffffff;">✅ Low Avalanche Risk ({risk_p:.1f}%)</div><div style="font-size:0.96rem;color:#bbf7d0;margin-top:4px;">Snowpack conditions appear relatively stable.</div></div></div>'
                st.markdown(verdict, unsafe_allow_html=True)
                st.markdown(
                    f'<div style="background:rgba(15,35,66,0.58);backdrop-filter:blur(12px);'
                    f'-webkit-backdrop-filter:blur(12px);border:1px solid rgba(125,211,252,0.2);'
                    f'border-radius:12px;padding:8px 12px;font-size:0.84rem;color:#cbd5e1;'
                    f'margin-top:8px;">🎯 <b>Primary Risk Drivers:</b> {primary_risk_drivers}</div>',
                    unsafe_allow_html=True,
                )

            assistant_context = {
                'Slope_Angle': float(slope),
                'New_Snowfall_cm': float(snow_cm),
                'Snow_Depth_cm': float(depth_cm),
                'Temperature_C': float(temp_c),
                'Wind_Speed_kmh': float(wind_kmh),
                'risk_p': float(risk_p),
                'Primary Risk Drivers': primary_risk_drivers,
            }
            render_ai_advisor(assistant_context)

            if st.button('📝 Log Current Scenario', key='log_prediction_scenario'):
                st.session_state.pred_history.append(latest_assessment)
                st.success('Current prediction added to history.')

            with st.expander('📜 Prediction History & Export PDF Report'):
                if st.session_state.pred_history:
                    st.dataframe(
                        pd.DataFrame(st.session_state.pred_history),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info('No prediction scenarios have been logged yet.')

                download_col, clear_col = st.columns(2)
                report_data, report_mime, report_filename = build_prediction_report(
                    latest_assessment,
                    st.session_state.pred_history,
                )
                download_col.download_button(
                    '📄 Download PDF Report',
                    data=report_data,
                    file_name=report_filename,
                    mime=report_mime,
                    use_container_width=True,
                )
                download_col.caption('Downloads as CSV if the optional fpdf package is unavailable.')
                if clear_col.button('🗑️ Clear History', key='clear_prediction_history', use_container_width=True):
                    st.session_state.pred_history = []
                    st.rerun()

        elif st.session_state.subtab == 'Historical':
            import os, base64
            rows = [
                ['1970 Huascaran Avalanche (Peru)', -9.1167, -77.6042, -1.0, 50, 55, 45, '18,000+', 'Triggered by a 7.9 magnitude offshore earthquake that dislodged a massive glacial ice and snow slab on Mount Huascaran.', '1.jpg'],
                ['1962 Ranrahirca Avalanche (Peru)', -9.1500, -77.6500, 0.5, 48, 50, 44, '4,000+', 'Over 13 million cubic yards of glacial ice and snow broke off Nevado Huascaran, burying the town of Ranrahirca.', '2.jpg'],
                ['1916 White Friday / Marmolada (Italy)', 46.4333, 11.8500, 1.0, 75, 60, 42, '2,000+', 'Heavy Alpine snowfall followed by sudden warming (+1.0°C) triggered massive slab avalanches across the Dolomites.', '3.jpg'],
                ['1951 Winter of Terror (Swiss/Austrian Alps)', 46.8000, 9.8300, 0.0, 78, 68, 39, '265', 'A series of 649 avalanches over three months caused by unprecedented Atlantic storm snowfall across the Alps.', '4.jpg'],
                ['1979 Lahaul Valley Avalanche (Himachal, India)', 32.5714, 77.0325, -4.0, 80, 65, 38, '200+', 'Five consecutive days of intense Himalayan blizzards overloaded steep 38-degree slopes in Lahaul Valley.', '5.jpg'],
                ['2021 Chamoli Rock & Ice Avalanche (India)', 30.4800, 79.7300, -2.0, 45, 52, 46, '200+', 'A massive hanging glacier and rock wedge detached from Ronti Peak, triggering a catastrophic debris and snow flow.', '6.jpg'],
                ['2012 Gayari Sector Avalanche (Karakoram)', 35.1800, 76.7600, -12.0, 62, 64, 41, '140', 'A kilometer-wide glacial ice and snow wall collapsed onto a high-altitude military camp near Siachen.', '7.jpg'],
                ['1954 Blons Avalanches (Vorarlberg, Austria)', 47.2200, 9.8200, -1.0, 70, 72, 37, '125', 'Over 2 meters of fresh snow fell in 24 hours with 72 km/h winds, sending twin powder avalanches into Blons.', '8.jpg'],
                ['1910 Wellington Train Disaster (USA)', 47.7462, -121.1329, 2.0, 65, 70, 40, '96', 'Nine days of heavy snow followed by warm rain and lightning sent a massive slab onto two stranded trains.', '9.jpg'],
                ['1999 Galtur Avalanche (Tyrol, Austria)', 46.9681, 10.1875, -1.5, 60, 75, 36, '31', 'A once-in-200-year storm packed 4 meters of wind-driven snow onto slopes above the Alpine village of Galtur.', '10.jpg'],
                ['2017 Rigopiano Hotel Avalanche (Italy)', 42.4300, 13.7800, 0.5, 68, 58, 35, '29', 'Over 2 meters of fresh snowfall destabilized by a cluster of central Italian earthquakes struck the Gran Sasso resort.', '11.jpg'],
                ['2014 Mount Everest Icefall Avalanche (Nepal)', 27.9800, 86.9200, -8.0, 42, 60, 48, '16', 'A huge serac ice block fractured off the West Shoulder of Everest into the Khumbu Icefall climbing route.', '12.jpg'],
            ]
            ddf = pd.DataFrame(rows, columns=['Disaster','lat','lon','Temp_C','Snow_cm','Wind_kmh','Slope','Casualties','Summary','Img'])
            sel = ddf.iloc[st.session_state.sel_idx]
            historical_profile = DISASTER_HISTORIES[str(sel['Disaster'])]
            historical_context = {
                'Event Type': 'Historical Avalanche Case Study',
                'Disaster': str(sel['Disaster']),
                'Casualties': str(sel['Casualties']),
                'Historical Summary': str(sel['Summary']),
                'Slope_Angle': float(sel['Slope']),
                'New_Snowfall_cm': float(sel['Snow_cm']),
                'Temperature_C': float(sel['Temp_C']),
                'Wind_Speed_kmh': float(sel['Wind_kmh']),
                'Historical Breakdown': historical_profile,
            }

            photo_uri = mtn_url
            base_num, _ = os.path.splitext(sel['Img'])
            for ext in ['.jpg', '.jpeg', '.png', '.webp']:
                cand = os.path.join('disaster_photos', base_num + ext)
                if os.path.exists(cand):
                    mime = 'image/png' if ext == '.png' else ('image/webp' if ext == '.webp' else 'image/jpeg')
                    with open(cand, 'rb') as pf:
                        photo_uri = f'data:{mime};base64,' + base64.b64encode(pf.read()).decode('utf-8')
                    break

            @st.dialog(f"📸 {sel['Disaster']}", width="medium")
            def show_full_photo():
                st.markdown(f'<div style="text-align:center;background:#061122;border-radius:14px;padding:10px;border:1px solid rgba(56,189,248,0.28);"><img src="{photo_uri}" style="max-height:340px;max-width:100%;width:auto;border-radius:10px;object-fit:contain;"></div>', unsafe_allow_html=True)
                st.markdown(f"**Summary:** {sel['Summary']}")
                st.info(f"Casualties: **{sel['Casualties']}** | Temp: **{sel['Temp_C']}°C** | Snowfall: **{sel['Snow_cm']} cm** | Wind: **{sel['Wind_kmh']} km/h** | Slope: **{sel['Slope']}°**")

            st.subheader('🌍 Historical Avalanches — Interactive Global Explorer (12 Events)')
            st.caption('Click any historical disaster on the right to view it on the map, or click the button below the photo to enlarge it.')

            mc, dc = st.columns([1.25, 1])
            with mc.container(border=True):
                st.markdown(
                    f'<div style="position:relative;overflow:hidden;border-radius:18px;margin-bottom:8px;border:1px solid rgba(56,189,248,0.35);">'
                    f'<img src="{photo_uri}" style="width:100%;height:190px;object-fit:cover;display:block;">'
                    f'<div style="position:absolute;inset:0;background:linear-gradient(180deg,rgba(4,12,24,0.12) 0%,rgba(4,12,24,0.92) 100%);"></div>'
                    f'<div style="position:absolute;bottom:12px;left:16px;right:16px;">'
                    f'<div style="font-size:1.2rem;font-weight:900;color:#ffffff;">📍 {sel["Disaster"]}</div>'
                    f'<div style="font-size:0.88rem;color:#e2e8f0;margin-top:2px;">{sel["Summary"]}</div>'
                    f'<div style="margin-top:6px;font-size:0.84rem;color:#38bdf8;font-weight:700;">'
                    f'Casualties: <span style="color:#f87171;">{sel["Casualties"]}</span> &nbsp;|&nbsp; '
                    f'Temp: {sel["Temp_C"]}°C &nbsp;|&nbsp; Snow: {sel["Snow_cm"]} cm &nbsp;|&nbsp; Wind: {sel["Wind_kmh"]} km/h &nbsp;|&nbsp; Slope: {sel["Slope"]}°'
                    f'</div></div></div>',
                    unsafe_allow_html=True
                )
                photo_button_col, test_button_col = st.columns(2)
                if photo_button_col.button(
                    '🔍 Click to Enlarge Full-Size Photo',
                    key='open_photo_modal',
                    use_container_width=True,
                ):
                    show_full_photo()
                if test_button_col.button(
                    '⚡ Test These Conditions in Predictor',
                    key='test_historical_conditions',
                    use_container_width=True,
                ):
                    is_f = 'Fahrenheit' in st.session_state.u_temp
                    is_in = 'Inches' in st.session_state.u_snow
                    is_mph = st.session_state.u_wind == 'mph'
                    historical_keys = predictor_widget_keys(is_f, is_in, is_mph)
                    historical_values = {
                        'slope': float(sel['Slope']),
                        'temp': (float(sel['Temp_C']) * 9.0 / 5.0 + 32.0) if is_f else float(sel['Temp_C']),
                        'snow': (float(sel['Snow_cm']) / 2.54) if is_in else float(sel['Snow_cm']),
                        'wind': (float(sel['Wind_kmh']) / 1.60934) if is_mph else float(sel['Wind_kmh']),
                        'depth': (150.0 / 2.54) if is_in else 150.0,
                    }
                    for parameter, value in historical_values.items():
                        for widget_key in historical_keys[parameter]:
                            st.session_state[widget_key] = value
                    st.session_state.page = 'Dashboard'
                    st.session_state.subtab = 'Predictor'
                    st.rerun()

                import pydeck as pdk
                other_df = ddf.drop(index=st.session_state.sel_idx)[['Disaster', 'lat', 'lon', 'Casualties']].copy()
                sel_df = ddf.iloc[[st.session_state.sel_idx]][['Disaster', 'lat', 'lon', 'Casualties']].copy()
                view_state = pdk.ViewState(latitude=float(sel['lat']), longitude=float(sel['lon']), zoom=8.2, pitch=0)

                layer_others = pdk.Layer(
                    'ScatterplotLayer',
                    data=other_df,
                    get_position='[lon, lat]',
                    get_fill_color=(56, 189, 248, 190),
                    radius_min_pixels=4,
                    radius_max_pixels=5,
                    stroked=True,
                    get_line_color=(255, 255, 255, 160),
                    line_width_min_pixels=1,
                    pickable=True,
                )
                layer_selected = pdk.Layer(
                    'ScatterplotLayer',
                    data=sel_df,
                    get_position='[lon, lat]',
                    get_fill_color=(239, 68, 68, 255),
                    radius_min_pixels=10,
                    radius_max_pixels=13,
                    stroked=True,
                    get_line_color=(255, 255, 255, 255),
                    line_width_min_pixels=2.5,
                    pickable=True,
                )
                st.pydeck_chart(pdk.Deck(layers=[layer_others, layer_selected], initial_view_state=view_state, tooltip={'text': '{Disaster}\nCasualties: {Casualties}'}), key=f"map_{st.session_state.sel_idx}", height=340)

            with dc.container(border=True):
                st.markdown('#### 🌍 Historical Disasters')
                scroll_box = st.container(height=310)
                for idx, r in ddf.iterrows():
                    is_active = (idx == st.session_state.sel_idx)
                    btn_label = f"📍 {r['Disaster']}  •  Casualties: {r['Casualties']}"
                    if scroll_box.button(btn_label, key=f"dis_btn_{idx}", use_container_width=True, type='primary' if is_active else 'secondary'):
                        st.session_state.sel_idx = idx
                        st.rerun()

                with st.container(border=True):
                    st.markdown('##### 🤖 AI Case Study: What Led to This Disaster')
                    with st.container(height=210):
                        for section, explanation in historical_profile.items():
                            st.markdown(f'**{section}**\n\n{explanation}')
                    if st.button(
                        '✨ Ask AI Deeper Questions',
                        key='ai_historical_deeper',
                        use_container_width=True,
                    ):
                        st.session_state.ai_messages = []
                        st.session_state.ai_chat_open = True
                    render_ai_advisor(historical_context)

        else:
            import os
            import pydeck as pdk

            live_left, live_right = st.columns([1.2, 1])
            selected_station_label = st.session_state.live_station
            selected_station = WEATHER_STATIONS[selected_station_label]
            if st.session_state.live_world_view:
                map_view_state = pdk.ViewState(
                    latitude=18.0,
                    longitude=10.0,
                    zoom=0.85,
                    pitch=0,
                )
            else:
                map_view_state = pdk.ViewState(
                    latitude=selected_station['lat'],
                    longitude=selected_station['lon'],
                    zoom=6.5,
                    pitch=0,
                )

            with live_left.container(border=True):
                st.markdown('#### 🗺️ Interactive Global Trekking Map')
                station_rows = [
                    {
                        'station_label': label,
                        'name': station['name'],
                        'landmark': station['landmark'],
                        'lat': station['lat'],
                        'lon': station['lon'],
                        'slope': station['slope'],
                        'depth': station['depth'],
                    }
                    for label, station in WEATHER_STATIONS.items()
                ]
                selected_rows = [
                    row for row in station_rows
                    if row['station_label'] == selected_station_label
                ]
                other_rows = [
                    row for row in station_rows
                    if row['station_label'] != selected_station_label
                ]

                other_layer = pdk.Layer(
                    'ScatterplotLayer',
                    id='other-himalaya-stations',
                    data=other_rows,
                    get_position='[lon, lat]',
                    get_fill_color=(56, 189, 248, 210),
                    radius_min_pixels=7,
                    radius_max_pixels=9,
                    pickable=True,
                    auto_highlight=True,
                )
                selected_layer = pdk.Layer(
                    'ScatterplotLayer',
                    id='selected-himalaya-station',
                    data=selected_rows,
                    get_position='[lon, lat]',
                    get_fill_color=(239, 68, 68, 255),
                    radius_min_pixels=11,
                    radius_max_pixels=13,
                    pickable=True,
                    auto_highlight=True,
                )
                map_event = st.pydeck_chart(
                    pdk.Deck(
                        layers=[other_layer, selected_layer],
                        initial_view_state=map_view_state,
                        tooltip={
                            'text': '{name}\n{landmark} ({slope}°)\nDepth: {depth} cm'
                        },
                    ),
                    key=f"live_map_{st.session_state.live_station}_{st.session_state.live_world_view}",
                    height=350,
                    on_select='rerun',
                    selection_mode='single-object',
                )

                selected_objects = map_event.selection.get('objects', {})
                clicked_station = next(
                    (
                        obj.get('station_label')
                        for objects in selected_objects.values()
                        for obj in objects
                        if obj.get('station_label') in WEATHER_STATIONS
                    ),
                    None,
                )
                if clicked_station is not None:
                    station_changed = clicked_station != st.session_state.live_station
                    view_changed = st.session_state.live_world_view
                    if station_changed or view_changed:
                        st.session_state.live_station = clicked_station
                        st.session_state.live_world_view = False
                        st.rerun()

                station_col, reset_col = st.columns([3, 1])
                selected_station_label = station_col.selectbox(
                    'Choose a mountain station',
                    options=list(WEATHER_STATIONS),
                    key='live_station',
                    label_visibility='collapsed',
                    on_change=zoom_to_live_station,
                )
                if reset_col.button('🌍 Reset World View', key='reset_live_world_view', use_container_width=True):
                    st.session_state.live_world_view = True
                    st.rerun()

            selected_station = WEATHER_STATIONS[selected_station_label]
            api_k = get_openweather_api_key()

            with live_right.container(border=True):
                st.markdown('#### 🌦️ Live Global Weather & AI Risk')
                st.markdown(f'**{selected_station["name"]}** · {selected_station["landmark"]}')

                weather_values = {
                    'Temperature': '—',
                    'Wind Speed': '—',
                    'Humidity': '—',
                    'Sky': '—',
                }
                observation_time = 'Unavailable'
                observation_datetime = None
                weather_error = None
                risk_prediction = None
                risk_percent = None

                if not api_k:
                    weather_error = 'API key not found in api_key.txt.'
                else:
                    try:
                        weather_data = fetch_station_weather(
                            api_k,
                            selected_station['lat'],
                            selected_station['lon'],
                        )
                    except WeatherFetchError as exc:
                        weather_error = str(exc)
                    else:
                        try:
                            observation_datetime = datetime.fromtimestamp(int(weather_data['dt']))
                            observation_time = observation_datetime.strftime('%H:%M')
                        except (KeyError, TypeError, ValueError, OSError, OverflowError):
                            observation_time = 'Unavailable'
                        main = weather_data.get('main') if isinstance(weather_data, dict) else None
                        wind = weather_data.get('wind') if isinstance(weather_data, dict) else None
                        weather = weather_data.get('weather') if isinstance(weather_data, dict) else None
                        snow = weather_data.get('snow') if isinstance(weather_data, dict) else None
                        if isinstance(main, dict) and isinstance(wind, dict):
                            try:
                                temperature = float(main['temp'])
                                wind_kmh = float(wind['speed']) * 3.6
                                humidity = int(main['humidity'])
                                snowfall_cm = (
                                    float(snow.get('1h', 0.0) or 0.0) * 24.0
                                    if isinstance(snow, dict)
                                    else 0.0
                                )
                            except (KeyError, TypeError, ValueError):
                                weather_error = 'OpenWeatherMap returned incomplete weather data.'
                            else:
                                sky = 'clear sky'
                                if isinstance(weather, list) and weather and isinstance(weather[0], dict):
                                    sky = str(weather[0].get('description') or sky)
                                weather_values = {
                                    'Temperature': f'{temperature:.1f} °C',
                                    'Wind Speed': f'{wind_kmh:.1f} km/h',
                                    'Humidity': f'{humidity}%',
                                    'Sky': sky.capitalize(),
                                }
                                live_input = pd.DataFrame(
                                    [[
                                        selected_station['slope'],
                                        snowfall_cm,
                                        selected_station['depth'],
                                        temperature,
                                        wind_kmh,
                                    ]],
                                    columns=[
                                        'Slope_Angle',
                                        'New_Snowfall_cm',
                                        'Snow_Depth_cm',
                                        'Temperature_C',
                                        'Wind_Speed_kmh',
                                    ],
                                )
                                risk_prediction = int(model.predict(live_input).item())
                                risk_percent = float(
                                    model.predict_proba(live_input).flatten()[-1] * 100
                                )
                        else:
                            weather_error = 'OpenWeatherMap returned incomplete weather data.'

                st.caption(f'🕒 Station Updated: {observation_time}')
                metric_col1, metric_col2 = st.columns(2)
                metric_col1.metric('Temperature', weather_values['Temperature'])
                metric_col2.metric('Wind Speed', weather_values['Wind Speed'])
                metric_col1.metric('Humidity', weather_values['Humidity'])
                metric_col2.metric('Sky', weather_values['Sky'])
                metric_col1.metric('Benchmark Slope', f'{selected_station["slope"]:.0f}°')
                metric_col2.metric('Benchmark Snow Depth', f'{selected_station["depth"]:.0f} cm')

                if weather_error:
                    st.warning(weather_error)
                elif risk_prediction is not None and risk_percent is not None:
                    if risk_prediction == 1:
                        risk_title = '⚠️ HIGH AVALANCHE RISK'
                        risk_message = 'Extreme caution is advised for benchmark terrain.'
                    else:
                        risk_title = '✅ LOW AVALANCHE RISK'
                        risk_message = 'Conditions appear relatively stable for benchmark terrain.'

                    risk_card_class = 'risk-high-card' if risk_prediction == 1 else 'risk-low-card'
                    risk_overlay_class = 'risk-high-ov' if risk_prediction == 1 else 'risk-low-ov'
                    risk_detail_color = '#fecaca' if risk_prediction == 1 else '#bbf7d0'
                    verdict = (
                        f'<div class="{risk_card_class}" style="margin-bottom:14px;">'
                        f'<img src="{mtn_url}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:right 20%;z-index:0;">'
                        f'<div class="{risk_overlay_class}"></div>'
                        f'<div style="position:relative;z-index:2;">'
                        f'<div style="font-size:1.38rem;font-weight:900;color:#ffffff;">{risk_title} ({risk_percent:.1f}%)</div>'
                        f'<div style="font-size:0.96rem;color:{risk_detail_color};margin-top:4px;">{risk_message}</div>'
                        f'</div></div>'
                    )
                    st.markdown(verdict, unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown('#### 📈 48-Hour Forecast Avalanche Risk % Trend')
                if not api_k:
                    st.warning('API key not found in api_key.txt.')
                else:
                    try:
                        forecast_data = fetch_station_forecast(
                            api_k,
                            selected_station['lat'],
                            selected_station['lon'],
                        )
                    except WeatherFetchError as exc:
                        st.warning(str(exc))
                    else:
                        forecast_entries = (
                            forecast_data.get('list')
                            if isinstance(forecast_data, dict)
                            else None
                        )
                        if not isinstance(forecast_entries, list) or not forecast_entries:
                            st.warning('OpenWeatherMap returned no forecast intervals.')
                        else:
                            try:
                                samples = []
                                for interval in forecast_entries[:16]:
                                    interval_snow = interval.get('snow')
                                    samples.append((
                                        datetime.fromtimestamp(int(interval['dt'])),
                                        float(interval['main']['temp']),
                                        float(interval['wind']['speed']) * 3.6,
                                        (
                                            float(interval_snow.get('3h', 0.0) or 0.0)
                                            if isinstance(interval_snow, dict)
                                            else 0.0
                                        ) * 8.0,
                                    ))
                            except (KeyError, TypeError, ValueError, OSError, OverflowError):
                                st.warning('OpenWeatherMap returned incomplete forecast intervals.')
                            else:
                                trend_input = pd.DataFrame(
                                    [
                                        [
                                            selected_station['slope'],
                                            snowfall,
                                            selected_station['depth'],
                                            temperature,
                                            wind_kmh,
                                        ]
                                        for _, temperature, wind_kmh, snowfall in samples
                                    ],
                                    columns=[
                                        'Slope_Angle',
                                        'New_Snowfall_cm',
                                        'Snow_Depth_cm',
                                        'Temperature_C',
                                        'Wind_Speed_kmh',
                                    ],
                                )
                                trend_risk = list(model.predict_proba(trend_input)[:, -1] * 100)
                                trend_times = [sample[0] for sample in samples]
                                if risk_percent is not None and observation_datetime is not None:
                                    trend_times.insert(0, observation_datetime)
                                    trend_risk.insert(0, risk_percent)

                                trend = go.Figure()
                                trend.add_trace(go.Scatter(
                                    x=trend_times,
                                    y=trend_risk,
                                    mode='lines+markers',
                                    name='Avalanche Risk',
                                    line=dict(color='#38bdf8', width=3, shape='spline', smoothing=0.6),
                                    marker=dict(color='#7dd3fc', size=6, line=dict(color='#0c1d38', width=2)),
                                    fill='tozeroy',
                                    fillcolor='rgba(56, 189, 248, 0.16)',
                                    hovertemplate='%{x|%a %b %d, %H:%M}<br>Risk: %{y:.1f}%<extra></extra>',
                                ))
                                trend.add_hline(
                                    y=50,
                                    line_dash='dash',
                                    line_color='rgba(248, 113, 113, 0.75)',
                                    line_width=1.5,
                                    annotation_text='High Risk Threshold (50%)',
                                    annotation_position='top left',
                                    annotation_font_color='#fca5a5',
                                )
                                trend.update_layout(
                                    paper_bgcolor='rgba(0,0,0,0)',
                                    plot_bgcolor='rgba(0,0,0,0)',
                                    font=dict(color='#e2e8f0'),
                                    margin=dict(t=18, b=24, l=18, r=18),
                                    height=340,
                                    showlegend=False,
                                    xaxis=dict(
                                        title='Local time',
                                        gridcolor='rgba(148,163,184,0.12)',
                                    ),
                                    yaxis=dict(
                                        title='Avalanche Risk (%)',
                                        range=[0, 100],
                                        gridcolor='rgba(148,163,184,0.16)',
                                    ),
                                )
                                st.plotly_chart(trend, width='stretch')

            if risk_percent is not None and weather_error is None:
                active_risk_factors = []
                if selected_station['slope'] > 30.0:
                    active_risk_factors.append(f'Slope {selected_station["slope"]:.1f}°')
                if snowfall_cm > 20.0:
                    active_risk_factors.append(f'24h snow {snowfall_cm:.1f} cm')
                if wind_kmh > 40.0:
                    active_risk_factors.append(f'Wind {wind_kmh:.1f} km/h')
                if temperature > -2.0:
                    active_risk_factors.append(f'Temperature {temperature:.1f}°C')
                live_context = {
                    'Station': selected_station_label,
                    'Landmark': selected_station['landmark'],
                    'Slope_Angle': float(selected_station['slope']),
                    'New_Snowfall_cm': float(snowfall_cm),
                    'Snow_Depth_cm': float(selected_station['depth']),
                    'Temperature_C': float(temperature),
                    'Wind_Speed_kmh': float(wind_kmh),
                    'risk_p': float(risk_percent),
                    'Primary Risk Drivers': ' · '.join(active_risk_factors)
                    or 'All terrain & weather indicators within stable limits',
                }
                render_ai_advisor(live_context)
