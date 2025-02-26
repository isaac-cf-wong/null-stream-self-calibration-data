all: download decompress

download:
	wget https://dcc.ligo.org/public/0177/T2100313/003/README
	wget https://dcc.ligo.org/public/0177/T2100313/003/LIGO_O1_cal_uncertainty.tgz
	wget https://dcc.ligo.org/public/0177/T2100313/003/LIGO_O2_cal_uncertainty.tgz	
	wget https://dcc.ligo.org/public/0177/T2100313/003/LIGO_O3_cal_uncertainty.tgz
	wget https://dcc.ligo.org/public/0177/T2100313/003/Virgo_O2_cal_uncertainty.tgz
	wget https://dcc.ligo.org/public/0177/T2100313/003/Virgo_O3_cal_uncertainty.tgz
	wget https://dcc.ligo.org/public/0177/T2100313/003/makeSamplePlot.py

decompress:
	tar -xzvf LIGO_O1_cal_uncertainty.tgz
	tar -xzvf LIGO_O2_cal_uncertainty.tgz
	tar -xzvf LIGO_O3_cal_uncertainty.tgz
	tar -xzvf Virgo_O2_cal_uncertainty.tgz
	tar -xzvf Virgo_O3_cal_uncertainty.tgz