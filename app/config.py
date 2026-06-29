# BBC 기사 분류 RNN 프로젝트 설정 파일

from dataclasses import dataclass
'''
@dataclass 장식자 (decorator : 데코레이터)
데이터를 저장하기 위한 클래스에 주로 사용함

일반적인 class 작성코드:
class 클래스명 : 
    def _init_(self) -> None:'
        self.필드명 = 초기값

    def_repr_(self) -> str
    # 저장된 필드 값들을 하나의 문자열(문자)로 만들어서 출력하는 메소드
'''

'''
    def_ep_(self, other:, object) -> bool:
    # 다른 config 객체 안의 필드값들과 이 객체 안의 필드값들이 모두 일치하는지 확인하는 메소드
        if isinstance(other, Config):
            return self.필드명 == oher.필드명.and....
            
    ==> 클래스 이름위에  @dataclass 표시하면
    init(), rep(), eq() 를 자동 생성해 주는 데코레이터임
'''

@dataclass
class Config:
    ''' 학습과 예측에 공통으로 사용하는 하이퍼파라미터를 한 곳에서 관리하는 클래스'''

    max_vocab : int = 5000                  #토큰화 사용할 최대 단어수
    max_len : int = 80                      #모든기사 문장의 길이를 동일하게 맞추기위함
    embed_dim: int = 64                     # 각 단어 정수를 몇차원의 임베딩 벡터로 바꿀지
    hidden_dim: int = 64                    # LSTM 내부 은닉 상태의 차원 수
    batch_size: int = 8                     # 한번의 학습 단계에서 모델에 넣을 샘플개수
    epochs: int = 8                         # 전체 학습 데이터를 몇번 반복해서 학습할지
    learning_rate: float = 0.001       # Adam 최적화 알고리즘 학습률
    test_size: float = 0.25            # 전체 데이터 중 평가데이터로 사용할 비율
    random_state: int = 42                  # 실험 결과 재현ㅇ르 위한 난수 고정
    model_path: str = '../models/bbc_lstm_model.pt'