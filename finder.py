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
from collections import defaultdict


MIN_FREQ_INDEX = 100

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

def interrogate_songs_table(song_id):
    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USERNAME, password=DB_PASSWORD, host=DB_IP, port=DB_PORT)
    cursor = conn.cursor()

    try:
        interrogate_song_query = "SELECT title FROM songs WHERE song_id=%s"
        cursor.execute(interrogate_song_query, (song_id,))
        received_song_title = cursor.fetchone()[0]
    except Exception as e:
        print(f"Error in finding {song_id} in songs table - reverting")
        conn.rollback()
        conn.close()
        return -1

    conn.commit()
    conn.close()

    return received_song_title

def interrogate_fingerprints_table(hash_list):
    conn = psycopg2.connect(dbname=DB_NAME, user=DB_USERNAME, password=DB_PASSWORD, host=DB_IP, port=DB_PORT)
    cursor = conn.cursor()

    try:
        interrogate_fingerprint_query = "SELECT song_id, offset_time, hash_key FROM fingerprints WHERE hash_key in %s"
        cursor.execute(interrogate_fingerprint_query, (tuple(hash_list), ))
        ret = cursor.fetchall()
    except Exception as e:
        print(f"Error in interrogating hashes - reverting")
        conn.rollback()
        conn.close()
        return -1

    conn.commit()
    conn.close()
    return ret


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 finder.py audioFile")
        return
    
    read_database_info()

    rawAudioFile = sys.argv[1]

    audio = AudioSegment.from_file(rawAudioFile)
    audio = audio.set_channels(1)
    audio = audio.set_frame_rate(11025)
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

    pairs_debug = []
    hashes = [] # format (hash_key, offset_time)
    hash_list = [] # format (hash_key)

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
                hashes.append((hash_string, peaks[i][0]))
                hash_list.append(hash_string)
                pairs_debug.append((i, j))
            if delta_time > MAX_DELTA_TIME:
                break
            if targets_found >= MAX_PAIRS_PER_PEAK:
                break


    print(f"Total hashes found: {len(hashes)}")
    
    finds = interrogate_fingerprints_table(hash_list)
    candidates = defaultdict(lambda: defaultdict(int))
    max_matches = defaultdict(int)
    best_delta = defaultdict(int)

    hash_map = defaultdict(list)
    for hash, t in hashes:
        hash_map[hash].append(t)

    for song_id, offset_time, hash_key in finds:
        if hash_key in hash_map:
            for t in hash_map[hash_key]:
                delta = offset_time - t
                candidates[song_id][delta] += 1
                if candidates[song_id][delta] > max_matches[song_id]:
                    max_matches[song_id] = candidates[song_id][delta]
                    best_delta[song_id] = delta


    best_song_id = max(max_matches, key=max_matches.get)
    score = max_matches[best_song_id]

    best_song_title = interrogate_songs_table(best_song_id)
    recording_delay = best_delta[best_song_id] * ((NPERSEG - NOVERLAP) / 11025)
    print(f"Song found: {best_song_title}")
    print(f"Recording is ahead of song with {recording_delay} seconds")
    print(f"Score: {score}")

    second_best_score = sorted(max_matches.items(), key=lambda x : x[1], reverse=True)[1][1]
    print(f"Second best score: {second_best_score}")
    if score < 1.5 * second_best_score:
        print("LOW CONFIDENCE")
    else:
        print("HIGH CONFIDENCE")

        


main()