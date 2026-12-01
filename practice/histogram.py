from pathlib import Path
import matplotlib.pyplot as plt
import scipy.io as sio


PROJECT_DIR = Path(__file__).resolve().parents[1]


def histogram_test(train_imp_flat,gen_imp,steps,imp_mean,imp_std):
    gen_imp = gen_imp * imp_std + imp_mean
    gen_imp = gen_imp.reshape(-1)

    plt.figure(figsize=(10,6))
    plt.hist(train_imp_flat, bins=50, density=True, color='steelblue', edgecolor='k',label="True Ip")
    plt.hist(gen_imp, bins=50, density=True, histtype='step', color='darkred', linewidth=1.5,label="Predicted Ip")
    plt.xlabel("Impedance Value")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.show()
    plt.savefig(f"{PROJECT_DIR}/output/result/no_condition/histogram/sample_lagrangian/" + 'compare_data_epoch500_steps_' +str(steps)+'.png')
    plt.close()

if __name__ == "__main__":
    generated = sio.loadmat(PROJECT_DIR / "output/result/data/predicted_imp_350_11_21_14_09.mat")
    generated = generated['pred_imp']
    histogram_test(generated)
