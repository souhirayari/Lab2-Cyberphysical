import irsim
import numpy as np
import matplotlib.pyplot as plt
import time

# ============================================
# FONCTIONS DE BASE
# ============================================

def est_arrive(robot, cible, tol=0.3):
    """Vérifie si le robot est arrivé"""
    x, y, _ = robot.state
    tx, ty, _ = cible
    return ((x - tx)**2 + (y - ty)**2)**0.5 < tol

def modifier_config(nom_fichier, bruit=None, capteurs=None):
    """Modifie le fichier de configuration"""
    with open(nom_fichier, 'r') as f:
        lignes = f.readlines()
    
    nouvelles_lignes = []
    for ligne in lignes:
        if bruit is not None and "std:" in ligne and "bruit" in "".join(lignes[max(0, lignes.index(ligne)-5):lignes.index(ligne)]):
            nouvelles_lignes.append(f"          std: {bruit}\n")
        elif capteurs is not None and "number:" in ligne and "faisceaux" in lignes[lignes.index(ligne)-1]:
            nouvelles_lignes.append(f"      number: {capteurs}\n")
        else:
            nouvelles_lignes.append(ligne)
    
    with open("temp_config.yaml", 'w') as f:
        f.writelines(nouvelles_lignes)
    
    return "temp_config.yaml"

def executer_test(bruit_std, test_num):
    """
    Exécute un test: aller à l'objectif et revenir
    """
    print(f"\n{'='*50}")
    print(f"TEST {test_num}: Bruit = {bruit_std}m")
    print('='*50)
    
    # Créer config avec ce bruit
    config_file = modifier_config("restaurant.yaml", bruit=bruit_std)
    
    # Charger environnement
    env = irsim.make(config_file)
    robot = env.robot
    
    # Positions
    position_initiale = [1.0, 1.0, 0.0]
    objectif = [10.5, 10.4, 0.0]
    
    resultats = {
        'aller': {'pas': 0, 'collision': False},
        'retour': {'pas': 0, 'collision': False}
    }
    
    # ========== ALLER ==========
    print("Phase 1: Aller à l'objectif...")
    robot.set_goal(objectif)
    pas_aller = 0
    
    while pas_aller < 1000:
        env.step()
        env.render()
        pas_aller += 1
        
        if robot.collision:
            print(f"  ❌ Collision au pas {pas_aller}!")
            resultats['aller']['collision'] = True
            break
            
        if est_arrive(robot, objectif):
            print(f"  ✅ Objectif atteint en {pas_aller} pas")
            resultats['aller']['pas'] = pas_aller
            break
    
    # Pause courte
    time.sleep(0.5)
    
    # ========== RETOUR ==========
    print("Phase 2: Retour à la position initiale...")
    robot.set_goal(position_initiale)
    pas_retour = 0
    
    while pas_retour < 1000:
        env.step()
        env.render()
        pas_retour += 1
        
        if robot.collision:
            print(f"  ❌ Collision au pas {pas_retour}!")
            resultats['retour']['collision'] = True
            break
            
        if est_arrive(robot, position_initiale):
            print(f"  ✅ Retour réussi en {pas_retour} pas")
            resultats['retour']['pas'] = pas_retour
            break
    
    env.end()
    
    # Calcul total
    total_pas = resultats['aller']['pas'] + resultats['retour']['pas']
    succes = not (resultats['aller']['collision'] or resultats['retour']['collision'])
    
    print(f"\nRésumé test {test_num}:")
    print(f"  Aller: {resultats['aller']['pas']} pas" + 
          (" (collision)" if resultats['aller']['collision'] else ""))
    print(f"  Retour: {resultats['retour']['pas']} pas" + 
          (" (collision)" if resultats['retour']['collision'] else ""))
    print(f"  Total: {total_pas} pas")
    print(f"  Succès: {'✅ OUI' if succes else '❌ NON'}")
    
    return {
        'bruit': bruit_std,
        'pas_aller': resultats['aller']['pas'],
        'pas_retour': resultats['retour']['pas'],
        'collision_aller': resultats['aller']['collision'],
        'collision_retour': resultats['retour']['collision'],
        'succes': succes
    }

# ============================================
# PROGRAMME PRINCIPAL
# ============================================

def main():
    print("\n" + "="*60)
    print("LAB 5 - Tests SLAM avec bruit variable")
    print("Robot Café: Aller-Retour")
    print("="*60)
    
    # Deux valeurs de bruit à tester
    bruits = [0.05, 0.2]  # 5cm et 20cm de bruit
    
    resultats_tests = []
    
    # Test 1: Bruit faible (0.05m)
    resultat1 = executer_test(bruits[0], 1)
    resultats_tests.append(resultat1)
    
    # Pause entre tests
    time.sleep(1)
    
    # Test 2: Bruit fort (0.2m)
    resultat2 = executer_test(bruits[1], 2)
    resultats_tests.append(resultat2)
    
    # ========== AFFICHER RÉSULTATS ==========
    print("\n" + "="*60)
    print("RÉSUMÉ DES TESTS")
    print("="*60)
    
    print("\nTableau des résultats:")
    print("-" * 70)
    print("Test | Bruit (m) | Aller (pas) | Retour (pas) | Collisions | Succès")
    print("-" * 70)
    
    for i, res in enumerate(resultats_tests, 1):
        collisions = "OUI" if res['collision_aller'] or res['collision_retour'] else "NON"
        succes = "✅" if res['succes'] else "❌"
        print(f"{i:4} | {res['bruit']:9} | {res['pas_aller']:11} | {res['pas_retour']:11} | {collisions:10} | {succes:6}")
    
    # ========== GRAPHIQUES ==========
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Graphique 1: Nombre de pas
    bruit_labels = [f"{res['bruit']}m" for res in resultats_tests]
    pas_aller = [res['pas_aller'] for res in resultats_tests]
    pas_retour = [res['pas_retour'] for res in resultats_tests]
    
    x = np.arange(len(bruit_labels))
    width = 0.35
    
    axes[0].bar(x - width/2, pas_aller, width, label='Aller', color='blue', alpha=0.7)
    axes[0].bar(x + width/2, pas_retour, width, label='Retour', color='green', alpha=0.7)
    axes[0].set_xlabel('Niveau de bruit')
    axes[0].set_ylabel('Nombre de pas')
    axes[0].set_title('Performance: Nombre de pas nécessaires')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bruit_labels)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for i, (aller, retour) in enumerate(zip(pas_aller, pas_retour)):
        axes[0].text(i - width/2, aller + 5, str(aller), ha='center')
        axes[0].text(i + width/2, retour + 5, str(retour), ha='center')
    
    # Graphique 2: Succès/Échec
    succes = [1 if res['succes'] else 0 for res in resultats_tests]
    echec = [0 if res['succes'] else 1 for res in resultats_tests]
    
    axes[1].bar(x, succes, width, label='Succès', color='green')
    axes[1].bar(x, echec, width, bottom=succes, label='Échec', color='red')
    axes[1].set_xlabel('Niveau de bruit')
    axes[1].set_ylabel('Résultat')
    axes[1].set_title('Taux de réussite')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bruit_labels)
    axes[1].legend()
    axes[1].set_ylim([0, 1.2])
    axes[1].grid(True, alpha=0.3)
    
    # Ajouter les pourcentages
    for i, s in enumerate(succes):
        if s == 1:
            axes[1].text(i, 0.5, "100%", ha='center', va='center', color='white', fontweight='bold')
        else:
            axes[1].text(i, 0.5, "0%", ha='center', va='center', color='white', fontweight='bold')
    
    plt.suptitle('Impact du bruit des capteurs sur la navigation du robot', fontsize=14)
    plt.tight_layout()
    plt.savefig('resultats_bruit_simple.png', dpi=150)
    
    # ========== RAPPORT SIMPLE ==========
    print("\n" + "="*60)
    print("CONCLUSIONS")
    print("="*60)
    
    meilleur_test = min(resultats_tests, key=lambda x: x['pas_aller'] + x['pas_retour'])
    pire_test = max(resultats_tests, key=lambda x: x['pas_aller'] + x['pas_retour'])
    
    print(f"\n1. Meilleure performance: Bruit = {meilleur_test['bruit']}m")
    print(f"   - Total pas: {meilleur_test['pas_aller'] + meilleur_test['pas_retour']}")
    print(f"   - Succès: {'OUI' if meilleur_test['succes'] else 'NON'}")
    
    print(f"\n2. Pire performance: Bruit = {pire_test['bruit']}m")
    print(f"   - Total pas: {pire_test['pas_aller'] + pire_test['pas_retour']}")
    print(f"   - Succès: {'OUI' if pire_test['succes'] else 'NON'}")
    
    print(f"\n3. Observations:")
    print(f"   - Bruit faible ({bruits[0]}m): Navigation précise")
    print(f"   - Bruit fort ({bruits[1]}m): Risque de collisions augmenté")
    
    print("\n4. Recommandations:")
    print("   - Maintenir le bruit < 0.1m pour une navigation fiable")
    print("   - Calibrer régulièrement les capteurs")
    print("   - Ajouter une marge de sécurité supplémentaire")
    
    print("\nFichier généré: resultats_bruit_simple.png")
    
    plt.show()

# ============================================
# EXÉCUTION
# ============================================

if __name__ == "__main__":
    main()