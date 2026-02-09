import sys
import ffmpeg
from pydub import AudioSegment, effects
import numpy as np
import scipy
from scipy import signal
from scipy.io import wavfile
import psycopg2
import os
import yaml
import matplotlib.pyplot as plt


MIN_FREQ_INDEX = 80

AMP_THRESHOLD_MIN = 200
MAX_PAIRS_PER_PEAK = 3
MIN_DELTA_TIME = 1
MAX_DELTA_TIME = 10
MAX_FREQUENCY_DELTA = 600
FRECQUENCY_APPROX = 10
NPERSEG = 4096
NOVERLAP = 3072
FREQUENCY_STEP = 20
TIME_STEP = 15

DB_NAME = ''
DB_USERNAME = ''
DB_PASSWORD = ''
DB_IP = ''
DB_PORT = 0


def read_database_info():
    global DB_NAME, DB_USERNAME, DB_PASSWORD, DB_IP, DB_PORT
    yaml_file = 'secrets.yaml'
    with open(yaml_file, 'r') as f:
        yaml_data = yaml.load(f, Loader=yaml.FullLoader)
        DB_NAME = yaml_data['DB_NAME']
        DB_USERNAME = yaml_data['DB_USERNAME']
        DB_PASSWORD = yaml_data['DB_PASSWORD']
        DB_IP = yaml_data['DB_IP']
        DB_PORT = yaml_data['DB_PORT']

    # get the windows ip on which DB is running from inside WSL
    DB_IP = os.popen("ip route show | grep -i default | awk '{ print $3}'").read().strip()


def find_peak(startX, startY, endX, endY, spectrogram):
    maxX, maxY = spectrogram.shape
    endX = min(endX, maxX)
    endY = min(endY, maxY)

    peakX = startX
    peakY = startY
    peakValue = spectrogram[startX][startY]

    for i in range(startX, endX):
        for j in range(startY, endY):
            if spectrogram[i][j] > peakValue:
                peakValue = spectrogram[i][j]
                peakX = i
                peakY = j

    return (peakX, peakY, peakValue)

def send_to_songs_table(filename):
    title = filename.split("/")[-1]

    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USERNAME, password=DB_PASSWORD, host=DB_IP, port=DB_PORT)
    cursor = conn.cursor()

    try:
        insert_song_query = "INSERT INTO songs (title) VALUES (%s) RETURNING song_id;"
        cursor.execute(insert_song_query, (title,))
        received_song_id = cursor.fetchone()[0]
    except Exception as e:
        print(f"Error in adding {title} to songs table - reverting")
        conn.rollback()
        conn.close()
        return -1

    conn.commit()
    conn.close()

    return received_song_id

def send_to_fingerprints_table(hashes):
    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USERNAME, password=DB_PASSWORD, host=DB_IP, port=DB_PORT)
    cursor = conn.cursor()

    try:
        insert_fingerprint_query = "INSERT INTO fingerprints (hash_key, song_id, offset_time) VALUES (%s, %s, %s)"
        cursor.executemany(insert_fingerprint_query, hashes)
    except Exception as e:
        print(f"Error in adding hashes - reverting")
        conn.rollback()
        conn.close()
        return -1

    conn.commit()
    conn.close()
    return 0


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 train.py audioFile")
        return
    
    read_database_info()

    rawAudioFile = sys.argv[1]

    audio = AudioSegment.from_file(rawAudioFile)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(11025)
    audio = effects.normalize(audio)
    raw_wav_data = audio.raw_data
    raw_data = np.frombuffer(raw_wav_data, dtype=np.int16)


    frequencies, timeSlices, spectrogram = signal.spectrogram(raw_data, fs=11025, nperseg=NPERSEG, noverlap=NOVERLAP)
    AMP_THRESHOLD = max(AMP_THRESHOLD_MIN, np.percentile(spectrogram, 95.0))

    peaks = []

    rows = len(frequencies)
    cols = len(timeSlices)
    peakCount = 0

    for stepRows in range(MIN_FREQ_INDEX, rows, FREQUENCY_STEP):
        for stepCols in range(0, cols, TIME_STEP):
            (peakX, peakY, peakValue) = find_peak(stepRows, stepCols, stepRows + FREQUENCY_STEP, stepCols + TIME_STEP, spectrogram)
            if peakValue < AMP_THRESHOLD:
                continue
            peakCount += 1
            peaks.append((peakY, peakX, peakValue))
    print(f"Total peaks found: {peakCount}")
    peaks.sort()

    song_id = send_to_songs_table(rawAudioFile)
    if song_id == -1:
        print("Couldnt add song to songs table - aborting ...")
        return

    hashes = [] # format (hash_key, song_id, offset_time)

    for i in range(len(peaks)):
        targets_found = 0
        for j in range(i + 1, len(peaks)):
            delta_time = peaks[j][0] - peaks[i][0]
            delta_frequency = abs(peaks[j][1] - peaks[i][1])
            frecv_anchor = (int)(peaks[i][1] // FRECQUENCY_APPROX) * FRECQUENCY_APPROX
            frecv_target = (int)(peaks[j][1] // FRECQUENCY_APPROX) * FRECQUENCY_APPROX
            if MIN_DELTA_TIME <= delta_time <= MAX_DELTA_TIME and delta_frequency < MAX_FREQUENCY_DELTA:
                targets_found += 1
                hash_string = f"{frecv_anchor}|{frecv_target}|{delta_time}"
                hashes.append((hash_string, song_id, peaks[i][0]))
            if delta_time > MAX_DELTA_TIME:
                break
            if targets_found >= MAX_PAIRS_PER_PEAK:
                break


    print(f"Total hashes created: {len(hashes)}")
    
    ret = send_to_fingerprints_table(hashes)
    if ret == -1:
        print(f"Couldnt add hashes of song_id={song_id} to hashes table - aborting ...")
        return


main()