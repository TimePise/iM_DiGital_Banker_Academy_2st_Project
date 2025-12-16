import pandas as pd
import os, time

# 세그먼트 분류, 이상치 처리 및 스케일링은 code 단에서 처리

def generate_feature(df_input: pd.DataFrame) -> pd.DataFrame:
    '''파생변수 생성 함수
    Args:
        df (pd.DataFrame): 전처리된 데이터프레임

    Returns:
        pd.DataFrame: 피처가 추가된 데이터프레임

    '''
    df = df_input.copy()
    e = 1e-6  # 아주 작은 값

    try:
        # 파생변수 생성
        print(f'[INFO] {"="*90}\n')
        print(f'[INFO] 파생변수 생성 시작..')

        print(f'\n[INFO] #1. 수신지표')

        # 예금잔액
        # = 요구불예금잔액 + 거치식예금잔액 + 적립식예금잔액
        df['예금잔액'] = df[['요구불예금잔액', '거치식예금잔액', '적립식예금잔액']].sum(axis=1)
        print(f'[INFO] 예금잔액 = 요구불예금잔액 + 거치식예금잔액 + 적립식예금잔액')

        # CASA_비율
        # = 요구불예금잔액 / 예금잔액 + e
        df['CASA_비율'] = df['요구불예금잔액'] / (df['예금잔액'] + e)
        print(f'[INFO] CASA_비율 = 요구불예금잔액 / (예금잔액 + {e})')

        print(f'\n[INFO] #2. 여신지표')

        # 여신금액
        # = 여신_운전자금대출잔액 + 여신_시설자금대출잔액
        df['여신금액'] = df[['여신_운전자금대출잔액', '여신_시설자금대출잔액']].sum(axis=1)
        print(f'[INFO] 여신금액 = 여신_운전자금대출잔액 + 여신_시설자금대출잔액')

        # 예대율
        # = 여신잔액 / 예금잔액 + e
        df['예대율'] = df['여신금액'] / (df['예금잔액'] + e)
        print(f'[INFO] 예대율 = 여신잔액 / (예금잔액 + {e})')

        print(f'\n[INFO] #3. 금융활동지표')

        # 카드거래금액
        # = 신용카드사용금액 + 체크카드사용금액
        df['카드거래금액'] = df[['신용카드사용금액', '체크카드사용금액']].sum(axis=1)
        print(f'[INFO] 카드거래금액 = 신용카드사용금액 + 체크카드사용금액')

        # 외환총금액
        # = 외환_수출실적금액 + 외환_수입실적금액
        df['외환총금액'] = df[['외환_수출실적금액', '외환_수입실적금액']].sum(axis=1)
        print(f'[INFO] 외환총금액 = 외환_수출실적금액 + 외환_수입실적금액')

        # 요구불거래금액
        # = 요구불입금금액 + 요구불출금금액
        df['요구불거래금액'] = df[['요구불입금금액', '요구불출금금액']].sum(axis=1)
        print(f'[INFO] 요구불거래금액 = 요구불입금금액 + 요구불출금금액')

        # 외환총거래건수
        # = 외환_수출실적거래건수 + 외환_수입실적거래건수
        df['외환총거래건수'] = df[['외환_수출실적거래건수', '외환_수입실적거래건수']].sum(axis=1)
        print(f'[INFO] 외환총거래건수 = 외환_수출실적거래건수 + 외환_수입실적거래건수')

        # 총거래금액
        # = 요구불거래금액 + 카드거래금액 + 외환총금액 + 창구거래금액
        # + 인터넷뱅킹거래금액 + 스마트뱅킹거래금액 + 폰뱅킹거래금액 + ATM거래금액 + 자동이체금액
        df['총거래금액'] = df[[
            '요구불거래금액', '카드거래금액', '외환총금액', '창구거래금액',
            '인터넷뱅킹거래금액', '스마트뱅킹거래금액', '폰뱅킹거래금액',
            'ATM거래금액', '자동이체금액'
        ]].sum(axis=1)
        print(f'[INFO] 총거래금액 = 요구불거래금액 + 카드거래금액 + 외환총금액 + 창구거래금액 + 인터넷뱅킹거래금액 + 스마트뱅킹거래금액 + 폰뱅킹거래금액 + ATM거래금액 + 자동이체금액')

        # 총거래건수
        # = 창구거래건수 + 인터넷뱅킹거래건수 + 스마트뱅킹거래건수 + 폰뱅킹거래건수 + ATM거래건수 + 자동이체거래건수 + 외환총거래건수
        df['총거래건수'] = df[[
            '창구거래건수', '인터넷뱅킹거래건수', '스마트뱅킹거래건수', 
            '폰뱅킹거래건수', 'ATM거래건수'
        ]].sum(axis=1)
        print(f'[INFO] 총거래건수 = 창구거래건수 + 인터넷뱅킹거래건수 + 스마트뱅킹거래건수 + 폰뱅킹거래건수 + ATM거래건수 + 자동이체거래건수 + 외환총거래건수')

        # 디지털민감도_금액 
        # = (카드거래금액 + 인터넷뱅킹거래금액 + 스마트뱅킹거래금액 + 폰뱅킹거래금액 + 자동이체금액) / 총거래금액 + e
        df['디지털민감도_금액'] = (df['카드거래금액'] + df['인터넷뱅킹거래금액'] + df['스마트뱅킹거래금액'] + df['폰뱅킹거래금액'] + df['자동이체금액']) / (df['총거래금액'] + e)
        print(f'[INFO] 디지털민감도_금액 = (카드거래금액 + 인터넷뱅킹거래금액 + 스마트뱅킹거래금액 + 폰뱅킹거래금액 + 자동이체금액) / (총거래금액 + {e})')

        print(f'\n[INFO] #4. 외환지표')

        # FX_비중
        # = 외환총금액 / (총거래금액 + e)
        df['FX_비중'] = df['외환총금액'] / (df['총거래금액'] + e)
        print(f'[INFO] FX_비중 = 외환총금액 / (총거래금액 + {e})')

    except Exception as e:
        print(f'[WARN] 파생변수 생성 중 오류 발생: {e}')

        return df_input

    return df

def pre_process(df_input: pd.DataFrame) -> pd.DataFrame:
    '''전처리 함수
    Args:
        df (pd.DataFrame): 원본 데이터프레임

    Returns:
        pd.DataFrame: 전처리된 데이터프레임

    '''

    df = df_input.copy()

    try:
        # 기준년월 매핑
        print(f'[INFO] {"="*90}\n')
        print(f'[INFO] 기준년월 매핑 시작..')

        def map_year_month(x: int) -> str:
            x = str(x)
            # return f"{x[:4]}-{x[4:]}"
            return pd.to_datetime(f"{x[:4]}-{x[4:]}", format="%Y-%m")

        df['기준년월'] = df['기준년월'].apply(map_year_month)
        print(f'[INFO] yyyymm -> yyyy-mm\n')
        print(f'[INFO] 기준년월 매핑 완료.')
        print(f'[INFO] {"="*90}\n')

        # 전담고객여부 매핑
        print(f'[INFO] 전담고객여부 매핑 시작..')
        df['전담고객여부'] = df['전담고객여부'].map({'N': False, 'Y': True})
        print(f'[INFO] Y -> True, N -> False\n')

        print(f'[INFO] 전담고객여부 매핑 완료.')
        print(f'[INFO] {"="*90}\n')

        # 좌수 매핑
        print(f'[INFO] 좌수 매핑 시작..')
        mapping_cnt = {
            "0개": 0.0,
            "1개": 1.0,
            "2개": 2.0,
            "2개초과 5개이하": 4.0,
            "5개초과 10개이하": 8.0,
            "10개초과 20개이하": 15.5,
            "20개초과 30개이하": 25.5,
            "30개초과 40개이하": 35.5,
            "40개초과 50개이하": 45.5,
            "50개 초과": 55.0
        }
        
        cols_to_map_cnt = [
            "요구불예금좌수", "거치식예금좌수", "적립식예금좌수",
            "수익증권좌수", "신탁좌수", "퇴직연금좌수",
            "여신_운전자금대출좌수", "여신_시설자금대출좌수",
            "신용카드개수"
        ]

        # 매핑 적용 (원본 컬럼 자체를 덮어쓰기) - replace로 벡터화
        df[cols_to_map_cnt] = df[cols_to_map_cnt].replace(mapping_cnt)

        print(f'[INFO] 변환 대상: {cols_to_map_cnt}\n')
        print(f'[INFO] 0개 -> 0.0')
        print(f'[INFO] 1개 -> 1.0')
        print(f'[INFO] 2개 -> 2.0')
        print(f'[INFO] 2개초과 5개이하 -> 4.0')
        print(f'[INFO] 5개초과 10개이하 -> 8.0')
        print(f'[INFO] 10개초과 20개이하 -> 15.5')
        print(f'[INFO] 20개초과 30개이하 -> 25.5')
        print(f'[INFO] 30개초과 40개이하 -> 35.5')
        print(f'[INFO] 40개초과 50개이하 -> 45.5')
        print(f'[INFO] 50개 초과 -> 55.0\n')

        print(f'[INFO] 좌수 매핑 완료.')
        print(f'[INFO] {"="*90}\n')

        # 건수 매핑
        print(f'[INFO] 건수 매핑 시작..')
        mapping_transaction = {
            "0건": 0.0,
            "1건": 1.0,
            "2건": 2.0,
            "2건초과 5건이하": 4.0,
            "5건초과 10건이하": 8.0,
            "10건초과 20건이하": 15.5,
            "20건초과 30건이하": 25.5,
            "30건초과 40건이하": 35.5,
            "40건초과 50건이하": 45.5,
            "50건 초과": 55.0
        }

        cols_to_map_transaction = [
            "외환_수출실적거래건수", "외환_수입실적거래건수",
            "창구거래건수", "인터넷뱅킹거래건수", "스마트뱅킹거래건수",
            "폰뱅킹거래건수", "ATM거래건수", "자동이체거래건수"
        ]

        # 매핑 적용 (원본 컬럼 자체를 덮어쓰기) - replace로 벡터화
        df[cols_to_map_transaction] = df[cols_to_map_transaction].replace(mapping_transaction)

        print(f'[INFO] 변환 대상: {cols_to_map_transaction}\n')
        print(f'[INFO] 0건 -> 0.0')
        print(f'[INFO] 1건 -> 1.0')
        print(f'[INFO] 2건 -> 2.0')
        print(f'[INFO] 2건초과 5건이하 -> 4.0')
        print(f'[INFO] 5건초과 10건이하 -> 8.0')
        print(f'[INFO] 10건초과 20건이하 -> 15.5')
        print(f'[INFO] 20건초과 30건이하 -> 25.5')
        print(f'[INFO] 30건초과 40건이하 -> 35.5')
        print(f'[INFO] 40건초과 50건이하 -> 45.5')
        print(f'[INFO] 50건 초과 -> 55.0\n')

        print(f'[INFO] 건수 매핑 완료.')
        print(f'[INFO] {"="*90}\n')

        # 파생변수 생성        
        df = generate_feature(df)

        print(f'[INFO] 파생변수 생성 완료.')
        print(f'[INFO] {"="*90}\n')

        # 결측치 처리
        print(f'[INFO] 결측치 처리 시작..')

        # 결측치는 사업장_시군구, 사업장_시도 컬럼에만 존재
        # 이 칼럼의 결측치는 '기타'로 대체
        df['사업장_시군구'] = df['사업장_시군구'].fillna('기타')
        df['사업장_시도'] = df['사업장_시도'].fillna('기타')
        print(f'[INFO] 사업장_시군구, 사업장_시도 컬럼의 결측치를 \"기타\"로 대체\n')

        print(f'[INFO] 결측치 처리 완료.')
        print(f'[INFO] {"="*90}\n')

        # 세그먼트 분류, 이상치 처리, 스케일링
        print(f'[INFO] 세그먼트 분류, 이상치 처리, 스케일링 과정은 이 함수에서는 다루지 않음')
        print(f'[INFO] 데이터프레임 전처리 완료.')
        print(f'[INFO] {"="*90}\n')

    except Exception as e:
        print(f'[WARN] 전처리 중 오류 발생: {e}')
        print(f'[INFO] 원본 데이터프레임 반환\n')

        return df_input

    return df

def load_data(filename: str) -> pd.DataFrame:
    '''
    데이터 로드 및 전처리 함수
    
    Params:
        filename : str : 불러올 csv 파일명
        
    Returns:
        pd.DataFrame : 전처리된 데이터프레임

    '''
    FILE_PATH = os.path.join(os.path.dirname(__file__), filename)

    print(f'[INFO] 데이터 로드 시작..')
    print(f'[INFO] 파일 경로: {FILE_PATH}')
    print(f'[INFO] {"="*90}\n')


    try:
        start_read = time.perf_counter()
        df = pd.read_csv(FILE_PATH, encoding='cp949')
        read_elapsed = time.perf_counter() - start_read
        print(f'[INFO] 데이터 로드 완료.')
        print(f'[INFO] {"="*90}\n')

        print(f'[INFO] 데이터 전처리 시작..')
        start_proc = time.perf_counter()
        df = pre_process(df)
        proc_elapsed = time.perf_counter() - start_proc
        print(f'[INFO] 데이터 전처리 완료.')

        total = read_elapsed + proc_elapsed
        print(f'[INFO] 데이터 최종 로드 완료!!')
        print(f'[INFO] {"="*90}\n')

        print(f'[INFO] 데이터 로드 시간: {read_elapsed:.3f}s')
        print(f'[INFO] 데이터 전처리 시간: {proc_elapsed:.3f}s')
        print(f'\n[INFO] 총 처리 시간: {total:.3f}s\n')

        return df

    except Exception:

        print(f"[WARN] 파일 로드 실패: {FILE_PATH}")
        print(f"[INFO] 기본 파일 \"imbank_data.csv\" 로드 시도")
        print(f'[INFO] {"="*90}\n')

        # 첫 파일 로드 실패 시 기본 파일로 다시 시도
        FILE_PATH2 = os.path.join(os.path.dirname(__file__), "imbank_data.csv")
        try:
            start_read = time.perf_counter()
            df = pd.read_csv(FILE_PATH2, encoding='cp949')
            read_elapsed = time.perf_counter() - start_read
            print(f'[INFO] 데이터 로드 완료.')
            print(f'[INFO] {"="*90}\n')

            print(f'[INFO] 데이터 전처리 시작..')
            start_proc = time.perf_counter()
            df = pre_process(df)
            proc_elapsed = time.perf_counter() - start_proc
            print(f'[INFO] 데이터 전처리 완료.')

            total = read_elapsed + proc_elapsed
            print(f'[INFO] 데이터 최종 로드 완료!!')
            print(f'[INFO] {"="*90}\n')

            print(f'[INFO] 데이터 로드 시간: {read_elapsed:.3f}s')
            print(f'[INFO] 데이터 전처리 시간: {proc_elapsed:.3f}s')
            print(f'\n[INFO] 총 처리 시간: {total:.3f}s\n')

            return df

        except Exception:
            print(f"[WARN] 데이터 로드 실패. 빈 데이터프레임 반환")
            return pd.DataFrame()
        